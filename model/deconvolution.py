"""Mixture-to-reference map (deconvolution).

Sources are measured mixtures (bulk samples or spatial spots); targets are a bank of pseudobulks built from an
annotated single-cell reference, each with a known cell-type composition. The estimated composition of a
mixture is the attention-weighted average of the compositions of the reference pseudobulks it attends to.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .attention import attention

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def library_normalize(X, total=1e4):
    return X / np.maximum(X.sum(1, keepdims=True), 1e-12) * total


# ------------------------------------------------------------------ reference bank
def match_gene_scale(ref_expr, mixtures):
    """Platform correction: rescale every reference gene so that its mean matches the median of the
    measured mixtures, then renormalise each cell."""
    scale = np.median(mixtures, 0) / np.maximum(ref_expr.mean(0), 1e-3)
    return library_normalize(ref_expr * scale)


def sample_compositions(rng, n, n_types, prior=None, prior_frac=0.5, concentrations=(0.5, 2, 8, 30)):
    """n compositions: first the pure types, then Dirichlet draws at several concentrations (near-pure to
    evenly mixed), a fraction `prior_frac` centred on the expected tissue composition `prior` and the rest
    on the uniform composition."""
    uniform = np.ones(n_types) / n_types
    n_prior = int(round((n - n_types) * prior_frac)) if prior is not None else 0
    rows = [np.eye(n_types)]
    for centre, count in ((prior, n_prior), (uniform, n - n_types - n_prior)):
        if count == 0:
            continue
        centre = np.maximum(centre / centre.sum(), 1e-6)
        centre = centre / centre.sum()
        per_conc = [count // len(concentrations) + (i < count % len(concentrations)) for i in range(len(concentrations))]
        rows += [rng.dirichlet(a * centre, size=m) for a, m in zip(concentrations, per_conc) if m > 0]
    return np.vstack(rows)


def make_pseudobulks(rng, compositions, cells_of_type, ref_expr, n_cells=100):
    """One pseudobulk per composition: draw `n_cells` reference cells according to the composition and sum
    their profiles. cells_of_type[k] = row indices of the reference cells of type k that may be drawn."""
    out = np.zeros((len(compositions), ref_expr.shape[1]))
    for i, comp in enumerate(compositions):
        counts = np.maximum(np.round(comp * n_cells).astype(int), 0)
        short = n_cells - counts.sum()                                      # rounding: adjust to n_cells
        if short > 0:
            counts[np.argsort(comp)[-short:]] += 1
        elif short < 0:
            present = np.flatnonzero(counts > 0)
            for _ in range(-short):
                counts[rng.choice(present)] -= 1
        for k in np.flatnonzero(counts > 0):
            out[i] += ref_expr[rng.choice(cells_of_type[k], size=counts[k], replace=True)].sum(0)
    return library_normalize(out)


def residual_groups(ref_expr, labels, n_groups=8):
    """Groups of reference cells that deviate from their cell-type mean in a similar direction: subtract
    each type's mean log profile, then k-means on the leading components of the residuals. A pseudobulk
    drawn from one group carries a coordinated shift (as a donor or batch would) with a known composition."""
    residual = np.log1p(ref_expr)
    for t in np.unique(labels):
        residual[labels == t] -= residual[labels == t].mean(0, keepdims=True)
    components = PCA(n_components=10, random_state=0).fit_transform(residual)
    return KMeans(n_clusters=n_groups, n_init=4, random_state=0).fit_predict(components)


def build_bank(ref_expr, labels, types, prior=None, n_keys=200, n_train=1000, n_groups=8):
    """Returns
      bank_expr, bank_comp    the reference bank that measured mixtures attend to (n_keys + n_train
                              pseudobulks drawn from the whole reference; the first rows are the pure types)
      train_expr, train_comp  training mixtures, each drawn from a single residual group; in training they
                              attend to the first n_keys rows of the bank"""
    n_types = len(types)
    cells_of_type = [np.flatnonzero(labels == t) for t in types]
    rng = np.random.default_rng(42)
    key_comp = sample_compositions(rng, n_keys, n_types, prior)
    key_expr = make_pseudobulks(rng, key_comp, cells_of_type, ref_expr)
    rng = np.random.default_rng(123)
    train_comp = sample_compositions(rng, n_train, n_types, prior)
    more_expr = make_pseudobulks(rng, train_comp, cells_of_type, ref_expr)

    group = residual_groups(ref_expr, labels, n_groups)
    train_expr = np.zeros_like(more_expr)
    for i in range(n_train):
        g = rng.integers(n_groups)
        in_group = [np.flatnonzero((labels == t) & (group == g)) for t in types]
        in_group = [c if len(c) else whole for c, whole in zip(in_group, cells_of_type)]   # type absent from the group
        train_expr[i] = make_pseudobulks(rng, train_comp[i:i + 1], in_group, ref_expr)[0]
    return np.vstack([key_expr, more_expr]), np.vstack([key_comp, train_comp]), train_expr, train_comp


# ------------------------------------------------------------------ model
class Deconvolver(nn.Module):
    """Attention from mixtures (queries) to reference pseudobulks (keys).
    Fixed input embedding: log1p -> z-score per gene -> principal components (all fitted on the bank).
    Learned: one residual encoder shared by queries and keys, and the temperature."""

    def __init__(self, bank_expr, mixtures, n_types, dim=30, hidden=64, top_k=10, tau=0.02):
        super().__init__()
        logged = np.log1p(bank_expr)
        mean, std = logged.mean(0), logged.std(0)
        std[std == 0] = 1
        pca = PCA(n_components=dim, random_state=0).fit((logged - mean) / std)
        buf = lambda x: torch.tensor(x, dtype=torch.float32)
        self.register_buffer("gene_mean", buf(mean)); self.register_buffer("gene_std", buf(std))
        self.register_buffer("pca_mean", buf(pca.mean_)); self.register_buffer("pca_axes", buf(pca.components_))
        self.scale = 1.0
        both = torch.cat([self.embed(buf(bank_expr)), self.embed(buf(mixtures))])
        self.scale = both.norm(dim=1).mean().item()                         # embeddings of mean length 1

        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.encoder[-1].weight); nn.init.zeros_(self.encoder[-1].bias)   # starts as the identity
        self.tau = nn.Parameter(torch.tensor(tau))
        self.n_types, self.top_k = n_types, top_k

    def embed(self, expr):
        z = (torch.log1p(expr / (expr.sum(1, keepdim=True) + 1e-8) * 1e4) - self.gene_mean) / self.gene_std
        return (z - self.pca_mean) @ self.pca_axes.T / self.scale

    def forward(self, queries, keys, key_comp):
        """queries, keys: embedded profiles; key_comp: compositions of the keys (pure types first).
        Returns the estimated compositions, the attention map and the encoder penalty."""
        dq, dk = self.encoder(queries), self.encoder(keys)                  # learned displacements
        shared = dq.mean(0, keepdim=True)
        if shared.norm() > (dq - shared).norm(dim=1).mean():                # a shift common to the whole query
            dq = dq - shared                                                # batch is not applied
        Q, K = queries + dq, keys + dk
        penalty = 0.5 * ((dq ** 2).sum(1).mean() + (dk ** 2).sum(1).mean())
        centre = K[:self.n_types].mean(0, keepdim=True)                     # mean of the pure-type keys
        A = attention(F.normalize(Q - centre, dim=1), F.normalize(K - centre, dim=1),
                      self.tau.clamp(min=1e-3), top_k=self.top_k)
        return A @ key_comp, A, penalty


def gene_dropout(expr, min_keep=0.1):
    """Each sample keeps every gene with its own probability, drawn uniformly from [min_keep, 1]."""
    keep = torch.rand(len(expr), 1, device=expr.device) * (1 - min_keep) + min_keep
    return expr * (torch.rand_like(expr) < keep).float()


def train(bank_expr, bank_comp, train_expr, train_comp, mixtures, n_keys=200, epochs=500, lr=5e-4,
          lam_consistency=0.3, lam_encoder=0.1, seed=0, verbose=True):
    """Loss = squared error of the compositions of the training mixtures (against the first n_keys keys)
            + lam_consistency x squared change of a measured mixture's estimate under gene dropout
            + lam_encoder x size of the encoder displacement.
    The measured mixtures enter training through their expression only, never through their proportions."""
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    model = Deconvolver(bank_expr, mixtures, bank_comp.shape[1]).to(device)
    mixtures, bank_comp, train_comp = t(mixtures), t(bank_comp), t(train_comp)
    with torch.no_grad():
        bank, queries, train_queries = model.embed(t(bank_expr)), model.embed(mixtures), model.embed(t(train_expr))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs - 20)
    for epoch in range(epochs):
        if epoch < 20:                                                      # linear warm-up
            for group in opt.param_groups:
                group["lr"] = lr * (0.1 + 0.9 * (epoch + 1) / 20)
        with torch.no_grad():
            estimate = model(queries, bank, bank_comp)[0]
        dropped, _, pen_drop = model(model.embed(gene_dropout(mixtures)), bank, bank_comp)
        consistency = ((dropped - estimate) ** 2).sum(1).mean()
        fitted, _, pen_fit = model(train_queries, bank[:n_keys], bank_comp[:n_keys])
        fit = ((fitted - train_comp) ** 2).sum(1).mean()
        loss = fit + lam_encoder * (pen_drop + pen_fit) + lam_consistency * consistency
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if epoch >= 20:
            sched.step()
        if verbose and (epoch == 0 or (epoch + 1) % 100 == 0):
            print(f"  seed {seed} epoch {epoch + 1:3d}/{epochs}: fit {fit.item():.4f}  "
                  f"consistency {consistency.item():.4f}  tau {model.tau.item():.4f}", flush=True)
    with torch.no_grad():
        composition, A, _ = model(queries, bank, bank_comp)
    return composition.cpu().numpy(), A.cpu().numpy()


# ------------------------------------------------------------------ untrained control
def untrained_control(bank_expr, bank_comp, mixtures, top_k=10):
    """The same bank read without any learning. Every mixture is compared with every reference pseudobulk
    by Pearson correlation of their log-normalised profiles; its composition is the average of the `top_k`
    most correlated pseudobulks, weighted by the correlations (negative ones count as zero)."""
    def centred(expr):
        logged = np.log1p(library_normalize(expr))
        logged = logged - logged.mean(1, keepdims=True)
        return logged / (np.linalg.norm(logged, axis=1, keepdims=True) + 1e-12)
    corr = centred(mixtures) @ centred(bank_expr).T
    best = np.argsort(-corr, axis=1)[:, :top_k]
    weight = np.clip(np.take_along_axis(corr, best, 1), 0, None)
    return (weight[:, :, None] * bank_comp[best]).sum(1) / (weight.sum(1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ spatial data
def smooth_between_spots(composition, coordinates, weight=0.5, rounds=3, n_neighbors=6):
    """For spatial spots, after training: every estimate is repeatedly averaged with the mean estimate of its
    adjacent spots (the `n_neighbors` nearest ones, made symmetric). Rows stay compositions."""
    nearest = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(coordinates).kneighbors(coordinates)[1][:, 1:]
    adjacent = np.zeros((len(coordinates), len(coordinates)), bool)
    adjacent[np.repeat(np.arange(len(coordinates)), n_neighbors), nearest.ravel()] = True
    adjacent = adjacent | adjacent.T
    average = adjacent / adjacent.sum(1, keepdims=True)
    for _ in range(rounds):
        composition = composition + weight * (average @ composition - composition)
    return composition

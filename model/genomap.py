"""Gene-to-grid map (genoMap).

Sources are genes, targets are the pixels of a square image. The map is learned without cell labels so that
co-expressed genes land on the same ring of the image; a cell is then drawn as an image by adding every gene's
expression to the gene's pixel.

Only the distance of a pixel from the image centre is encoded in the keys, so the one decision made per gene is
its ring. Position around a ring carries no information.
"""
import numpy as np
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from .attention import attention

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ inputs
def preprocess(adata, n_genes=6400):
    """Counts -> library-size normalisation -> highly variable genes -> zero mean, unit variance per gene.
    Returns the expression matrix (cells x genes) and the gene names."""
    adata = adata.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.filter_genes(adata, min_cells=1)
    logged = sc.pp.log1p(adata, copy=True)
    sc.pp.highly_variable_genes(logged, n_top_genes=n_genes, flavor="seurat")
    adata = adata[:, logged.var["highly_variable"].values]
    X = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    X = (X - X.mean(0, dtype=np.float64)) / X.std(0, ddof=1, dtype=np.float64)
    return X.astype(np.float32), np.asarray(adata.var_names)


def gene_embedding(X, dim=32, n_cells=15000, seed=42):
    """Each gene's loadings on the leading principal components of the expression matrix (the query inputs)."""
    rows = np.random.default_rng(seed).choice(len(X), min(n_cells, len(X)), replace=False)
    Xs = torch.from_numpy(X[rows])
    torch.manual_seed(seed)
    _, s, V = torch.pca_lowrank(Xs - Xs.mean(0), q=dim, niter=5)
    return (V * s).numpy()


def gene_correlation(X, n_cells=15000, seed=43):
    """Absolute Pearson correlation between genes (the structure the layout has to reproduce)."""
    rows = np.random.default_rng(seed).choice(len(X), min(n_cells, len(X)), replace=False)
    Z = torch.from_numpy(X[rows]).to(device)
    Z = (Z - Z.mean(0)) / Z.std(0).clamp(min=1e-6)
    C = (Z.T @ Z).abs() / len(Z)
    return C.fill_diagonal_(0.0)


# ------------------------------------------------------------------ model
class GenoMap(nn.Module):
    """Attention from genes (queries) to pixels (keys).
    Learned: one linear map of the gene embeddings and the temperature. The keys are fixed."""

    def __init__(self, gene_emb, grid=40, sigma=0.12):
        super().__init__()
        dim = gene_emb.shape[1]
        axis = torch.arange(grid, dtype=torch.float32) - (grid - 1) / 2
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        radius = torch.sqrt(xx.flatten() ** 2 + yy.flatten() ** 2)          # of every pixel, in pixels
        r01 = radius / radius.max()

        # keys: sinusoidal encoding of the pixel radius
        freq = float(grid) ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        keys = torch.zeros(grid * grid, dim)
        keys[:, 0::2] = torch.sin(radius[:, None] * freq)
        keys[:, 1::2] = torch.cos(radius[:, None] * freq)
        self.register_buffer("keys", keys)

        # distance between two pixels: 0 on the same ring, rising smoothly to 1 as the rings move apart
        gap2 = (r01[:, None] - r01[None, :]) ** 2
        self.register_buffer("pixel_dist", 1.0 - torch.exp(-gap2 / (2.0 * sigma ** 2)))

        # rings = sets of pixels at exactly the same radius
        r_round = np.round(r01.numpy(), 6)
        ring_of_pixel = np.searchsorted(np.unique(r_round), r_round)
        self.n_rings = int(ring_of_pixel.max()) + 1
        self.ring_pixels = [np.flatnonzero(ring_of_pixel == k) for k in range(self.n_rings)]
        self.register_buffer("ring_onehot", F.one_hot(torch.from_numpy(ring_of_pixel), self.n_rings).float())

        # queries: gene embeddings (rescaled to a mean length of 4) passed through one learned linear map
        emb = torch.from_numpy(gene_emb).float()
        self.register_buffer("gene_emb", emb * (4.0 / emb.norm(dim=1).mean()))
        self.W_q = nn.Linear(dim, dim)
        self.scale = dim ** 0.5
        with torch.no_grad():                                               # start with scores of spread 4
            scores = self.W_q(self.gene_emb) @ self.keys.T / self.scale
            self.log_tau = nn.Parameter(torch.log((scores.std() / 4.0).clamp(min=1e-3)))
        self.pixel = self.weight = None

    def soft_map(self):
        """A[g, p]: attention of gene g over the pixels."""
        tau = self.log_tau.exp().clamp(min=1e-3)
        return attention(self.W_q(self.gene_emb), self.keys, tau, scale=self.scale)

    @torch.no_grad()
    def assign(self):
        """Give every gene one pixel. A gene takes the ring it attends to most, with that attention as its
        weight. Within a ring, genes are dealt to the ring's pixels in order of decreasing weight."""
        ring_mass = (self.soft_map() @ self.ring_onehot).cpu().numpy()      # genes x rings
        ring, weight = ring_mass.argmax(1), ring_mass.max(1)
        pixel = np.empty(len(ring), np.int64)
        dealt = np.zeros(self.n_rings, int)
        for g in np.argsort(-weight):
            seats = self.ring_pixels[ring[g]]
            pixel[g] = seats[dealt[ring[g]] % len(seats)]
            dealt[ring[g]] += 1
        self.pixel = torch.from_numpy(pixel).to(self.keys.device)
        self.weight = torch.from_numpy(weight.astype(np.float32)).to(self.keys.device)

    def hard_map(self):
        """One pixel per gene in the forward pass, gradients through the soft attention (straight-through)."""
        A = self.soft_map()
        H = torch.zeros_like(A)
        H[torch.arange(len(A), device=A.device), self.pixel] = 1.0
        return A + (H - A).detach()

    def matching_loss(self, T, gene_corr, n_genes=768):
        """Gene-gene distance (1 - |correlation|) against the expected pixel distance under the map,
        on a random subset of genes."""
        idx = torch.randperm(len(T), device=T.device)[:n_genes]
        layout_dist = T[idx] @ self.pixel_dist @ T[idx].T
        gene_dist = 1.0 - gene_corr[idx][:, idx]
        gene_dist.fill_diagonal_(0.0)
        return ((gene_dist - layout_dist) ** 2).mean()


def train_layout(gene_emb, gene_corr, grid=40, epochs=20, steps=150, lam_match=3.0, lam_spread=1.0,
                 warmup=3, seed=42, verbose=True):
    """Learn the layout without cell labels. Loss = distance matching (ramped in over `warmup` epochs)
    + spread (keeps genes from piling onto a few pixels). Genes are re-assigned after every epoch."""
    np.random.seed(seed); torch.manual_seed(seed)
    model = GenoMap(gene_emb, grid).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    genes_per_pixel = len(gene_emb) / grid ** 2
    model.assign()
    for epoch in range(epochs):
        ramp = min(1.0, (epoch + 1) / warmup)
        for _ in range(steps):
            T = model.hard_map()
            spread = (((T.sum(0) - genes_per_pixel) / genes_per_pixel) ** 2).mean()
            loss = ramp * lam_match * model.matching_loss(T, gene_corr) + lam_spread * spread
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.assign()
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0):
            used = torch.bincount(model.pixel, minlength=grid ** 2)
            print(f"  epoch {epoch + 1:2d}/{epochs}: {int((used > 0).sum())}/{grid ** 2} pixels used, "
                  f"at most {int(used.max())} genes on one pixel", flush=True)
    return model.pixel.cpu().numpy(), model.weight.cpu().numpy()


# ------------------------------------------------------------------ images
def to_images(X, pixel, weight, grid=40):
    """Cells x genes -> cells x grid x grid. Every gene adds weight x expression to its pixel."""
    T = sparse.csr_matrix((weight, (np.arange(len(pixel)), pixel)), shape=(len(pixel), grid * grid))
    return np.asarray(X @ T, dtype=np.float32).reshape(-1, grid, grid)


def ring_image(profile, pixel, weight, grid=40):
    """Display of one expression profile (for example the mean of a cell type) as rings: the weighted
    expression of the genes on each one-pixel-wide ring, spread evenly over the ring; negative rings are
    drawn as zero."""
    axis = np.arange(grid) - (grid - 1) / 2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    band = np.floor(np.sqrt(xx.ravel() ** 2 + yy.ravel() ** 2)).astype(int)
    pixels_per_band = np.bincount(band)
    value = np.bincount(band[pixel], weights=profile * weight, minlength=len(pixels_per_band)) / pixels_per_band
    return np.maximum(value, 0.0)[band].reshape(grid, grid)

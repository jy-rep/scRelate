"""Gene-to-grid map (genoMap).

Sources are genes, targets are the pixels of a square image. The map is learned without cell labels so that
co-expressed genes land on the same ring of the image; a cell is then drawn as an image by adding every gene's
expression to the gene's pixel. Before that, each gene's value can be re-estimated from the genes on neighbouring
rings (`reestimate`), which is how the images are prepared for classification.

A gene's query is a learned summary of its expression across groups of cells; a pixel's key encodes its distance
from the image centre and its angle. Co-expression decides the ring of a gene. The angle only spreads the genes
of a ring around it and carries no expression information.
"""
import numpy as np
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans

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


def gene_profiles(X, n_groups=256, n_cells=15000, seed=42):
    """Each gene's expression across label-free groups of cells (the query inputs).
    Cells are grouped by k-means on 50 principal components; a profile holds the gene's mean in every group,
    times the square root of the group size. Returns genes x groups."""
    rows = np.random.default_rng(seed).choice(len(X), min(n_cells, len(X)), replace=False)
    Xs = torch.from_numpy(X[rows])
    mean = Xs.mean(0, keepdim=True)
    torch.manual_seed(seed)
    _, _, V = torch.pca_lowrank(Xs - mean, q=50, niter=5)
    Z = np.concatenate([((torch.from_numpy(X[i:i + 8192]) - mean) @ V).numpy() for i in range(0, len(X), 8192)])
    group = MiniBatchKMeans(n_groups, random_state=seed, n_init=3, batch_size=4096).fit_predict(Z)
    total = np.zeros((n_groups, X.shape[1]), np.float64)
    np.add.at(total, group, X)
    size = np.bincount(group, minlength=n_groups).astype(np.float64)
    return (total / np.sqrt(np.maximum(size, 1.0))[:, None]).T.astype(np.float32)


def gene_correlation(X, n_cells=15000, seed=43):
    """Absolute Pearson correlation between genes (the structure the layout has to reproduce)."""
    rows = np.random.default_rng(seed).choice(len(X), min(n_cells, len(X)), replace=False)
    Z = torch.from_numpy(X[rows]).to(device)
    Z = (Z - Z.mean(0)) / Z.std(0).clamp(min=1e-6)
    C = (Z.T @ Z).abs() / len(Z)
    return C.fill_diagonal_(0.0)


# ------------------------------------------------------------------ model
class GenoMap(nn.Module):
    """Attention from genes (queries) to pixels (keys). The keys are fixed.
    Learned: a linear autoencoder of the gene profiles (its latent feature is the radial part of the query),
    one angular embedding per gene, and the two temperatures."""

    def __init__(self, profiles, grid=40, dim=32, sigma=0.12, n_angles=64, seed=42):
        super().__init__()
        n_genes, n_groups = profiles.shape
        axis = torch.arange(grid, dtype=torch.float32) - (grid - 1) / 2
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        radius = torch.sqrt(xx.flatten() ** 2 + yy.flatten() ** 2)          # of every pixel, in pixels
        r01 = radius / radius.max()
        self.pixel_angle = (torch.atan2(yy.flatten(), xx.flatten()).numpy() / (2 * np.pi)) % 1.0   # fraction of a turn

        # radial keys: sinusoidal encoding of the pixel radius
        freq = float(grid) ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        keys = torch.zeros(grid * grid, dim)
        keys[:, 0::2] = torch.sin(radius[:, None] * freq)
        keys[:, 1::2] = torch.cos(radius[:, None] * freq)
        self.register_buffer("keys", keys)

        # angular keys: four harmonics of the angle, on a ring of `n_angles` positions
        harmonics = torch.arange(1, 5, dtype=torch.float32)
        code = lambda turn: torch.cat([torch.cos(2 * np.pi * turn[:, None] * harmonics[None, :]),      # noqa: E731
                                       torch.sin(2 * np.pi * turn[:, None] * harmonics[None, :])], 1)
        self.register_buffer("angle_keys", code((torch.arange(n_angles, dtype=torch.float32) + 0.5) / n_angles))
        self.register_buffer("fine_angles", torch.linspace(0, 1, 721)[:-1])   # for reading a gene's preferred angle
        self.register_buffer("fine_keys", code(self.fine_angles))

        # distance between two pixels: 0 on the same ring, rising smoothly to 1 as the rings move apart
        gap2 = (r01[:, None] - r01[None, :]) ** 2
        self.register_buffer("pixel_dist", 1.0 - torch.exp(-gap2 / (2.0 * sigma ** 2)))

        # rings = sets of pixels at exactly the same radius
        r_round = np.round(r01.numpy(), 6)
        self.ring_of_pixel = np.searchsorted(np.unique(r_round), r_round)
        self.n_rings = int(self.ring_of_pixel.max()) + 1
        self.ring_pixels = [np.flatnonzero(self.ring_of_pixel == k) for k in range(self.n_rings)]
        self.register_buffer("ring_onehot", F.one_hot(torch.from_numpy(self.ring_of_pixel), self.n_rings).float())

        # radial part of the query: the latent feature of a linear autoencoder of the gene profile
        prof = torch.from_numpy(profiles).float()
        self.register_buffer("profiles", prof * float(4.0 / prof.norm(dim=1).mean()))     # mean length 4
        nn.Linear(dim, dim)                     # unused; keeps the random numbers of the published layouts
        self.encoder = nn.Linear(n_groups, dim)
        self.decoder = nn.Linear(dim, n_groups)
        self.scale = dim ** 0.5
        with torch.no_grad():                                               # start with scores of spread 4
            scores = self.encoder(self.profiles) @ self.keys.T / self.scale
            self.log_tau = nn.Parameter(torch.log((scores.std() / 4.0).clamp(min=1e-3)))

        # angular part of the query: one learned embedding per gene
        self.angle_emb = nn.Parameter(torch.randn(n_genes, 8, generator=torch.Generator().manual_seed(1000 + seed)))
        with torch.no_grad():
            scores = self.angle_query() @ self.angle_keys.T
            self.log_tau_angle = nn.Parameter(torch.log((scores.std() / 4.0).clamp(min=1e-3)))
        self.tie_break = np.random.default_rng(0).permutation(n_genes) / float(n_genes)
        self.pixel = self.weight = None

    def query(self):
        """Radial part of the query: the encoder's latent feature of every gene profile."""
        return self.encoder(self.profiles)

    def angle_query(self):
        return self.angle_emb - self.angle_emb.mean(0, keepdim=True)

    def soft_map(self):
        """A[g, p]: attention of gene g over the pixels (through their radius)."""
        tau = self.log_tau.exp().clamp(min=1e-3)
        return attention(self.query(), self.keys, tau, scale=self.scale)

    def angle_map(self):
        """Attention of gene g over the angles."""
        tau = self.log_tau_angle.exp().clamp(min=1e-3)
        return attention(self.angle_query(), self.angle_keys, tau)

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

    @torch.no_grad()
    def seat_by_angle(self):
        """Final pixel of every gene: the pixels of a ring are filled evenly in the order of the genes'
        preferred angles (ties broken at random)."""
        pixel = self.pixel.cpu().numpy()
        angle = self.fine_angles[(self.angle_query() @ self.fine_keys.T).argmax(1)].cpu().numpy() + 1e-6 * self.tie_break
        ring = self.ring_of_pixel[pixel]
        seat = pixel.copy()
        for k in np.unique(ring):
            genes = np.flatnonzero(ring == k)
            genes = genes[np.argsort(angle[genes], kind="stable")]
            seats = self.ring_pixels[k]
            seats = seats[np.argsort(self.pixel_angle[seats], kind="stable")]
            seat[genes] = seats[np.minimum((np.arange(len(genes)) * len(seats)) // len(genes), len(seats) - 1)]
        return seat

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

    def reconstruction_loss(self):
        """Relative error of the autoencoder in recovering the gene profiles from the queries."""
        return ((self.decoder(self.query()) - self.profiles) ** 2).sum(1).mean() / (self.profiles ** 2).sum(1).mean()


def train_layout(profiles, gene_corr, grid=40, epochs=20, steps=150, lam_match=3.0, lam_spread=1.0, lam_recon=1.0,
                 warmup=3, seed=42, verbose=True):
    """Learn the layout without cell labels. Loss = distance matching (ramped in over `warmup` epochs)
    + spread (keeps genes from piling onto a few pixels, and onto a few angles) + reconstruction of the gene
    profiles. Genes are re-assigned after every epoch. Returns each gene's pixel, its weight and its query."""
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = GenoMap(profiles, grid, seed=seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    genes_per_pixel = len(profiles) / grid ** 2
    genes_per_angle = len(profiles) / model.angle_keys.shape[0]
    model.assign()
    for epoch in range(epochs):
        ramp = min(1.0, (epoch + 1) / warmup)
        for _ in range(steps):
            T = model.hard_map()
            spread = (((T.sum(0) - genes_per_pixel) / genes_per_pixel) ** 2).mean()
            loss = ramp * lam_match * model.matching_loss(T, gene_corr) + lam_spread * spread
            loss = loss + lam_recon * model.reconstruction_loss()
            spread_angle = (((model.angle_map().sum(0) - genes_per_angle) / genes_per_angle) ** 2).mean()
            loss = loss + lam_spread * spread_angle
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.assign()
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0):
            used = torch.bincount(model.pixel, minlength=grid ** 2)
            print(f"  epoch {epoch + 1:2d}/{epochs}: {int((used > 0).sum())}/{grid ** 2} pixels used, "
                  f"at most {int(used.max())} genes on one pixel", flush=True)
    with torch.no_grad():
        query = model.query().cpu().numpy()
    return model.seat_by_angle(), model.weight.cpu().numpy(), query


# ------------------------------------------------------------------ re-estimation
@torch.no_grad()
def reestimation_matrix(query, pixel, grid=40, width=1.0, ridge=0.01):
    """Re-estimation of each gene's value in a cell from the genes on neighbouring rings, as one matrix.
    For every gene, the cell's values are fitted to the gene queries by least squares, with nearer rings
    weighted more (Gaussian of the radial distance, `width` pixels); the fitted value replaces the measured one.
    Returns genes x genes (on the device): re-estimated values = values @ matrix.T"""
    Q = torch.linalg.qr(torch.from_numpy(query).float().to(device)).Q       # orthonormal basis of the queries
    dim = Q.shape[1]
    row, col = pixel // grid, pixel % grid
    radius = torch.from_numpy(np.hypot(row - (grid - 1) / 2, col - (grid - 1) / 2)).float().to(device)
    near = torch.exp(-(radius[:, None] - radius[None, :]) ** 2 / (2 * width ** 2))          # genes x genes
    # weighted least squares around every gene: (sum_h near[g, h] q_h q_h^T + ridge) coef = sum_h near[g, h] q_h x_h
    gram = (near @ (Q[:, :, None] * Q[:, None, :]).reshape(len(Q), -1)).reshape(len(Q), dim, dim)
    gram = gram + ridge * (gram.diagonal(dim1=1, dim2=2).sum(1) / dim)[:, None, None] * torch.eye(dim, device=device)
    return near * (torch.linalg.solve(gram, Q[:, :, None]).squeeze(2) @ Q.T)                # x_hat[g] = sum_h fit[g, h] x[h]


def reestimate(X, query, pixel, grid=40, width=1.0, ridge=0.01):
    """Cells x genes -> cells x genes, every value re-estimated from the genes on neighbouring rings."""
    return (torch.from_numpy(X).to(device) @ reestimation_matrix(query, pixel, grid, width, ridge).T).cpu().numpy()


def image_matrix(query, pixel, weight, grid=40):
    """The whole drawing step as one genes x pixels matrix (on the device): re-estimation, then every gene
    adds weight x value to its pixel. Images = values @ matrix."""
    T = torch.zeros(len(pixel), grid * grid, device=device)
    T[torch.arange(len(pixel), device=device), torch.from_numpy(pixel).to(device)] = torch.from_numpy(weight).to(device)
    return reestimation_matrix(query, pixel, grid).T @ T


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

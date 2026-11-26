"""Developmental transition map.

Sources and targets are the same cell populations (k-means groups at three resolutions, no cell labels).
A population's query encodes its transcriptional change signal (the part of its unspliced profile not explained
by its spliced profile); a population's key encodes its spliced profile. Training makes the expected move toward
the attended populations point along the change signal.

From the population maps follow, without any starting state:
  * an ordering of all cells in time (net-flow potential),
  * a cell-to-cell transition matrix on the nearest-neighbour graph,
and, with or without a starting cell, a weighted transition matrix for displayed directions.
"""
import numpy as np
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse import csgraph
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from .attention import attention

EPS = 1e-6


# ------------------------------------------------------------------ inputs
def preprocess(adata, n_genes=2000, n_pcs=30, n_neighbors=30):
    """adata.X = counts, adata.layers['spliced' / 'unspliced'] = spliced and unspliced counts.
    Returns library-size-normalised spliced (S) and unspliced (U) matrices of the highly variable genes,
    the principal components and the nearest neighbours of every cell (column 0 is the cell itself)."""
    a = adata.copy()
    a.var_names_make_unique()
    detected = lambda M: np.asarray((M > 0).sum(0)).ravel() >= 20
    a = a[:, detected(a.layers["spliced"]) & detected(a.layers["unspliced"])].copy()
    sc.pp.normalize_total(a)
    sc.pp.normalize_total(a, layer="spliced")
    sc.pp.normalize_total(a, layer="unspliced")
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=min(n_genes, a.n_vars))
    a = a[:, a.var["highly_variable"]].copy()
    sc.pp.pca(a, n_comps=n_pcs, random_state=0)
    pca = a.obsm["X_pca"].astype(np.float32)
    dense = lambda M: np.asarray(M.toarray() if sparse.issparse(M) else M, dtype=np.float32)
    neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(pca).kneighbors(pca)[1]
    return dict(S=dense(a.layers["spliced"]), U=dense(a.layers["unspliced"]), pca=pca, neighbors=neighbors,
                genes=np.asarray(a.var_names))


def gene_context(S, U):
    """Twelve summary statistics per gene, standardised across genes. The two encoders are shared by all
    genes and receive these statistics in place of the gene's identity."""
    mean_s, mean_u, sd_s, sd_u = S.mean(0), U.mean(0), S.std(0), U.std(0)
    Sc, Uc = S - mean_s, U - mean_u
    corr = (Sc * Uc).mean(0) / (sd_s * sd_u + EPS)
    # slope of u on s among the 5 % of cells with the highest expression (steady-state slope) and its fit
    level = S / np.clip(S.max(0), 1e-3, None) + U / np.clip(U.max(0), 1e-3, None)
    top = level >= np.percentile(level, 95, axis=0)
    slope_top = (top * S * U).sum(0) / np.maximum((top * S * S).sum(0), 1e-12)
    fit_top = 1 - ((U - slope_top * S) ** 2).sum(0) / np.maximum((Uc ** 2).sum(0), 1e-12)
    slope_all = (Sc * Uc).sum(0) / np.maximum((Sc ** 2).sum(0), 1e-12)
    skew_s = ((Sc / (sd_s + EPS)) ** 3).mean(0)
    stats = np.stack([
        np.log1p(mean_s), np.log1p(mean_u), np.log((sd_u + EPS) / (sd_s + EPS)), corr,
        np.log(np.clip(slope_top, 1e-3, 1e3)), np.clip(fit_top, -1, 1),
        (S > 0).mean(0), (U > 0).mean(0), np.log1p(S.max(0)) - np.log1p(mean_s), np.clip(skew_s, -10, 10),
        np.log(np.clip(slope_all, 1e-3, 1e3)), mean_u / (mean_u + mean_s + EPS)], 1).astype(np.float32)
    stats = (stats - stats.mean(0)) / (stats.std(0) + EPS)
    return np.clip(stats, -3, 3)


def make_populations(S, U, pca, neighbors, k_list=(10, 30, 100), min_edges=10):
    """Group cells by k-means at each resolution. Two populations are adjacent when at least `min_edges`
    nearest-neighbour edges connect them. Returns, per resolution, the population of every cell, the
    adjacency (self included) and the mean spliced / unspliced profile of every population."""
    n, k = neighbors.shape
    levels = []
    for K in k_list:
        pop = KMeans(n_clusters=K, random_state=0, n_init=4).fit(pca).labels_.astype(np.int64)
        edges = np.zeros((K, K))
        np.add.at(edges, (np.repeat(pop, k), pop[neighbors].ravel()), 1)
        adjacent = (edges + edges.T) >= min_edges
        np.fill_diagonal(adjacent, True)
        average = np.zeros((K, n), np.float32)
        average[pop, np.arange(n)] = 1
        average /= average.sum(1, keepdims=True)
        levels.append(dict(K=K, pop=pop, adjacent=torch.from_numpy(adjacent),
                           s_mean=torch.from_numpy(average @ S), u_mean=torch.from_numpy(average @ U)))
    return levels


def change_signal(levels, S, U):
    """Adds to every resolution the population tokens:
      state   spliced profile of the population (centred)
      change  unspliced profile minus slope x spliced profile: the part of u not explained by s.
              One slope per gene, fitted across the populations of the finest resolution.
    Genes are weighted by sd(change)^-0.75 so that no gene dominates. `*_std` are the same quantities
    standardised per gene across populations (the encoder inputs)."""
    t = lambda x: torch.from_numpy(np.asarray(x, np.float32))
    mean_s, mean_u = t(S.mean(0)), t(U.mean(0))
    var_s, var_u = t(S.var(0) + EPS), t(U.var(0) + EPS)
    cov = t(((U - U.mean(0)) * (S - S.mean(0))).mean(0))

    finest = max(levels, key=lambda lv: lv["K"])
    s_c = finest["s_mean"] - finest["s_mean"].mean(0)
    u_c = finest["u_mean"] - finest["u_mean"].mean(0)
    slope = ((u_c * s_c).sum(0) / (s_c ** 2).sum(0).clamp_min(1e-9)).clamp_min(1e-3)

    sd_change = (var_u - 2 * slope * cov + slope ** 2 * var_s).clamp_min(1e-8).sqrt()   # across cells
    gene_weight = sd_change ** -0.75
    for lv in levels:
        state = (lv["s_mean"] - mean_s) * gene_weight
        change = ((lv["u_mean"] - mean_u) - slope * (lv["s_mean"] - mean_s)) * gene_weight
        change = change - change.mean(0)                                    # centre across populations
        centred = state - state.mean(0)                                     # remove the one shared pull toward
        change = change - (change * centred).sum() / ((centred ** 2).sum() + EPS) * centred   # the mean state
        lv["state"], lv["change"] = state, change
        lv["state_std"] = (state - state.mean(0)) / (state.std(0) + EPS)
        lv["change_std"] = (change - change.mean(0)) / (change.std(0) + EPS)
    return levels


# ------------------------------------------------------------------ model
class TransitionMap(nn.Module):
    """Attention from populations to their adjacent populations. Two small encoders, shared by all genes,
    turn every (population, gene) pair into a unit-length token of 8 numbers."""

    def __init__(self, n_context, dim=8, hidden=32, tau=0.1):
        super().__init__()
        self.query_encoder = nn.Sequential(nn.Linear(1 + n_context, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.key_encoder = nn.Sequential(nn.Linear(1 + n_context, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.tau = tau

    def forward(self, change, state, adjacent, context):
        """change, state: populations x genes (standardised). Returns populations x populations."""
        n_pop, n_genes = change.shape
        ctx = context[None].expand(n_pop, n_genes, -1)
        r, s = change[..., None], state[..., None]
        # query: odd in the change signal, so reversing the signal reverses the direction
        q = self.query_encoder(torch.cat([r, ctx], -1)) - self.query_encoder(torch.cat([-r, ctx], -1))
        k = self.key_encoder(torch.cat([s, ctx], -1))
        Q = F.normalize(q, dim=-1).flatten(1) / n_genes ** 0.5              # unit length per population
        K = F.normalize(k, dim=-1).flatten(1) / n_genes ** 0.5
        return attention(Q, K, self.tau, mask=adjacent, antisymmetric=True)


def train(levels, context, steps=400, lr=3e-3, seed=0, verbose=True):
    """Loss: minus the cosine between the expected move in spliced expression toward the attended
    populations and the population's change signal, averaged over populations and resolutions.
    Returns the trained model and one transition matrix per resolution."""
    context = torch.from_numpy(context)
    torch.manual_seed(seed)
    model = TransitionMap(context.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for step in range(steps):
        loss = 0.0
        for lv in levels:
            T = model(lv["change_std"], lv["state_std"], lv["adjacent"], context)
            move = T @ lv["state"] - lv["state"]
            loss = loss - F.cosine_similarity(move, lv["change"], dim=-1).mean()
        loss = loss / len(levels)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if verbose and (step % 100 == 0 or step == steps - 1):
            print(f"  step {step:3d}: loss {loss.item():+.4f}", flush=True)
    with torch.no_grad():
        maps = [model(lv["change_std"], lv["state_std"], lv["adjacent"], context).numpy() for lv in levels]
    return model, maps


# ------------------------------------------------------------------ from populations to cells
def neighbor_average(neighbors):
    """Row-normalised graph of every cell with itself and its (symmetrised) nearest neighbours."""
    n, k = neighbors.shape
    G = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), neighbors.ravel())), shape=(n, n))
    G = G.maximum(G.T) + sparse.eye(n, format="csr")
    G.data[:] = 1.0
    return sparse.diags(1.0 / np.asarray(G.sum(1)).ravel()) @ G


def smooth(values, neighbors, rounds=50):
    """Repeatedly average every cell with its graph neighbours."""
    G = neighbor_average(neighbors)
    for _ in range(rounds):
        values = G @ values
    return values


def rank01(x):
    return np.argsort(np.argsort(x)) / (len(x) - 1)


def net_flow_potential(T_pop):
    """One number per population such that differences between adjacent populations match the net flows
    T[a, b] - T[b, a] (least squares). It rises from net sources to net sinks."""
    K = len(T_pop)
    a, b = np.triu_indices(K, 1)
    linked = (T_pop[a, b] + T_pop[b, a]) > 0
    a, b = a[linked], b[linked]
    incidence = np.zeros((len(a), K))
    incidence[np.arange(len(a)), b] = 1
    incidence[np.arange(len(a)), a] = -1
    return np.linalg.lstsq(incidence, (T_pop - T_pop.T)[a, b], rcond=None)[0]


def cell_ordering(maps, levels, neighbors, rounds=50):
    """Ordering of all cells in time, without a starting state: each cell takes its population's potential,
    rank-normalised across cells, averaged over the resolutions and smoothed over the neighbour graph."""
    order = np.mean([rank01(net_flow_potential(T.astype(float))[lv["pop"]]) for T, lv in zip(maps, levels)], 0)
    return smooth(order, neighbors, rounds)


def cell_transitions(maps, levels, neighbors):
    """Cell-level transition matrix (cells x neighbours, aligned with `neighbors`): the weight of a neighbour
    is the transition probability from the cell's population to the neighbour's population, summed over the
    resolutions; rows sum to one and a cell does not transition to itself."""
    T = np.zeros(neighbors.shape, np.float32)
    for T_pop, lv in zip(maps, levels):
        pop = lv["pop"]
        T += T_pop[pop[:, None], pop[neighbors]]
    T[:, 0] = 0.0
    return T / np.maximum(T.sum(1, keepdims=True), 1e-12)


def to_sparse(T, neighbors):
    n, k = neighbors.shape
    return sparse.csr_matrix((T.ravel().astype(float), (np.repeat(np.arange(n), k), neighbors.ravel())), shape=(n, n))


def ordering_from_start(T, neighbors, start_cell, rounds=50):
    """Ordering with a prior: shortest-path distance from the starting cell over the cell-level map, with
    edge cost -log(transition probability); rank-normalised and smoothed like the prior-free ordering."""
    cost = to_sparse(T, neighbors)
    cost.data = -np.log(np.maximum(cost.data, 1e-300))
    dist = csgraph.dijkstra(cost, directed=True, indices=start_cell)
    dist[~np.isfinite(dist)] = dist[np.isfinite(dist)].max() + 1
    return smooth(rank01(dist), neighbors, rounds)


def weight_by_ordering(T, neighbors, order):
    """Transitions weighted by how far they advance along the ordering; those that do not advance are set
    to zero and rows are renormalised. Used for displayed directions and fate probabilities."""
    W = T * np.maximum(order[neighbors] - order[:, None], 0.0)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def starting_cell(score, groups, embedding):
    """Prior: the most central cell (in the embedding) of the group with the highest mean score."""
    best = max(np.unique(groups), key=lambda g: score[groups == g].mean())
    cells = np.flatnonzero(groups == best)
    centre = embedding[cells].mean(0)
    return int(cells[np.argmin(((embedding[cells] - centre) ** 2).sum(1))]), best


def project(T, neighbors, embedding, rounds=3):
    """Displayed direction of every cell: its expected displacement toward its neighbours in the embedding,
    smoothed by a few rounds of neighbour averaging."""
    M = to_sparse(T, neighbors)
    V = M @ embedding - np.asarray(M.sum(1)) * embedding
    G = neighbor_average(neighbors)
    for _ in range(rounds):
        V = 0.67 * V + 0.33 * (G @ V)
    return V


# ------------------------------------------------------------------ evaluation against a known lineage
def project_scvelo(T, neighbors, embedding):
    """Direction of every cell by scVelo's velocity-embedding rule: the unit displacements toward its
    neighbours, weighted by the transition probabilities, minus their unweighted mean. Used to score a
    transition matrix as it is, without an ordering."""
    V = np.zeros_like(embedding, dtype=float)
    for i in range(len(T)):
        reached = (T[i] > 0) & (neighbors[i] != i)
        if not reached.any():
            continue
        step = embedding[neighbors[i][reached]] - embedding[i]
        length = np.linalg.norm(step, axis=1)
        step = step / np.where(length > 0, length, 1.0)[:, None]
        V[i] = T[i][reached] @ step - T[i][reached].mean() * step.sum(0)
    return V


def direction_correctness(V, embedding, groups, lineage, neighbors):
    """Cross-boundary direction correctness (CBDir). For every lineage step A -> B, take the cells of A that
    have neighbours in B and average the cosine between a cell's direction and its displacement to those
    neighbours; the score is the mean over the lineage steps (1 = all directions follow the lineage)."""
    per_step = []
    for source, target in lineage:
        cosines = []
        for i in np.flatnonzero(groups == source):
            across = neighbors[i][groups[neighbors[i]] == target]
            if len(across) == 0:
                continue
            step = embedding[across] - embedding[i]
            cosines.append(np.mean(step @ V[i] / (np.linalg.norm(step, axis=1) * np.linalg.norm(V[i]) + 1e-30)))
        per_step.append(np.mean(cosines))
    return float(np.mean(per_step))

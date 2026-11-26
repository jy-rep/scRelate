"""Example 2 - developmental transition map.
Learn population-to-successor maps for pancreatic endocrinogenesis, order the cells in time without a starting
state, and draw directions without and with a prior (one starting cell).

    python run_trajectory.py         ->  results/trajectory/
"""
import os

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model import trajectory as tj

torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "trajectory")
os.makedirs(OUT, exist_ok=True)

# 1. spliced / unspliced counts, 2,000 highly variable genes, neighbour graph
adata = ad.read_h5ad(os.path.join(HERE, "data", "trajectory", "pancreas.h5ad"))
adata.X = adata.layers["spliced"].copy()
data = tj.preprocess(adata)
S, U, neighbors = data["S"], data["U"], data["neighbors"]
umap = np.asarray(adata.obsm["X_umap"], float)
clusters = adata.obs["clusters"].astype(str).to_numpy()
print(f"{S.shape[0]} cells x {S.shape[1]} genes")

# 2. populations at three resolutions, their tokens, and the transition maps between them
levels = tj.change_signal(tj.make_populations(S, U, data["pca"], neighbors, k_list=(10, 30, 100)), S, U)
model, maps = tj.train(levels, tj.gene_context(S, U), seed=0)

# 3. from populations to cells
T = tj.cell_transitions(maps, levels, neighbors)                # cells x 30 neighbours
order = tj.cell_ordering(maps, levels, neighbors)               # time ordering, no starting state

# 4. prior: one starting cell, chosen by transcriptome breadth (number of genes detected per cell)
breadth = np.asarray((adata.layers["spliced"] > 0).sum(1)).ravel()
start, start_group = tj.starting_cell(breadth, clusters, umap)
order_prior = tj.ordering_from_start(T, neighbors, start)
print(f"starting cell {start} ({start_group})")

# 5. displayed directions: transitions weighted by how far they advance along the ordering
arrows = tj.project(tj.weight_by_ordering(T, neighbors, order), neighbors, umap)
arrows_prior = tj.project(tj.weight_by_ordering(T, neighbors, order_prior), neighbors, umap)

print("mean position in the ordering (0 = earliest, 1 = latest):")
print(f"  {'cluster':16s} {'no prior':>9s} {'with prior':>11s}")
for c in sorted(np.unique(clusters), key=lambda c: order_prior[clusters == c].mean()):
    print(f"  {c:16s} {order[clusters == c].mean():9.2f} {order_prior[clusters == c].mean():11.2f}")

# 6. direction correctness against the known lineage of this tissue (the lineage is used only here)
#    no prior: the transition map as it is; with prior: the displayed directions
LINEAGE = [("Ductal", "Ngn3 low EP"), ("Ngn3 low EP", "Ngn3 high EP"), ("Ngn3 high EP", "Pre-endocrine"),
           ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta"), ("Pre-endocrine", "Delta"), ("Pre-endocrine", "Epsilon")]
score = tj.direction_correctness(tj.project_scvelo(T, neighbors, umap), umap, clusters, LINEAGE, neighbors)
score_prior = tj.direction_correctness(arrows_prior, umap, clusters, LINEAGE, neighbors)
print(f"direction correctness (CBDir): no prior {score:.2f}, with prior {score_prior:.2f}")
pd.DataFrame({"setting": ["no prior", "with prior"], "direction_correctness": [score, score_prior]}).to_csv(
    os.path.join(OUT, "direction_correctness.csv"), index=False)

np.savez_compressed(
    os.path.join(OUT, "transition_map.npz"), cell_transitions=T, neighbors=neighbors, ordering=order,
    ordering_prior=order_prior, start_cell=start, arrows=arrows, arrows_prior=arrows_prior,
    **{f"population_map_K{lv['K']}": M for lv, M in zip(levels, maps)},
    **{f"population_K{lv['K']}": lv["pop"] for lv in levels})
torch.save(model.state_dict(), os.path.join(OUT, "model.pt"))


# 7. figure
def grid_arrows(ax, xy, vec, n=22, min_cells=5):
    """Mean direction of the cells in every square of an n x n grid, drawn at equal length."""
    lo, hi = xy.min(0), xy.max(0)
    cell = np.minimum(((xy - lo) / (hi - lo) * n).astype(int), n - 1)
    square = cell[:, 0] * n + cell[:, 1]
    count = np.bincount(square, minlength=n * n)
    keep = count >= min_cells
    mean = lambda v: (np.bincount(square, weights=v, minlength=n * n) / np.maximum(count, 1))[keep]
    x, y, u, v = mean(xy[:, 0]), mean(xy[:, 1]), mean(vec[:, 0]), mean(vec[:, 1])
    length = np.hypot(u, v) + 1e-12
    ax.quiver(x, y, u / length, v / length, angles="xy", scale=n * 1.4, width=0.004, color="k")


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for c in np.unique(clusters):
    m = clusters == c
    axes[0].scatter(umap[m, 0], umap[m, 1], s=4, label=c)
    axes[0].text(*np.median(umap[m], 0), c, fontsize=7, ha="center")
axes[0].set_title("annotated clusters")
for ax, o, v, title in ((axes[1], order, arrows, "ordering and directions, no prior"),
                        (axes[2], order_prior, arrows_prior, "ordering and directions, with prior")):
    sc = ax.scatter(umap[:, 0], umap[:, 1], c=o, s=4, cmap="viridis")
    grid_arrows(ax, umap, v)
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, fraction=0.04, label="position in the ordering")
axes[2].scatter(*umap[start], marker="*", s=250, c="red", edgecolors="k", zorder=5)
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "trajectory.png"), dpi=200)
print("results written to", OUT)

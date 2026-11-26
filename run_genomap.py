"""Example 1 - gene-to-grid map (genoMap).
Learn a label-free gene layout for a breast cancer atlas and draw cells as images.

    python run_genomap.py            ->  results/genomap/
"""
import os

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import genomap as gm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "genomap")
os.makedirs(OUT, exist_ok=True)
GRID = 40

# 1. expression matrix: 6,400 highly variable genes, standardised per gene
adata = ad.read_h5ad(os.path.join(HERE, "data", "genomap", "breast_atlas_subset.h5ad"))
X, genes = gm.preprocess(adata, n_genes=6400)
print(f"{X.shape[0]} cells x {X.shape[1]} genes")

# 2. learn the layout (no cell labels are used)
corr = gm.gene_correlation(X)
pixel, weight, query = gm.train_layout(gm.gene_profiles(X), corr, grid=GRID)

row, col = pixel // GRID, pixel % GRID
radius = np.sqrt((row - (GRID - 1) / 2) ** 2 + (col - (GRID - 1) / 2) ** 2)
pd.DataFrame({"gene": genes, "row": row, "col": col, "radius": radius.round(3), "weight": weight}).to_csv(
    os.path.join(OUT, "layout.csv"), index=False)

# 3. check: genes on the same ring are more strongly co-expressed than genes on different rings
corr = corr.cpu().numpy()
same_ring = np.isclose(radius[:, None], radius[None, :])
np.fill_diagonal(same_ring, False)
different = ~same_ring
np.fill_diagonal(different, False)
print(f"mean |correlation| of gene pairs: same ring {corr[same_ring].mean():.4f}, "
      f"different rings {corr[different].mean():.4f}")

# 4. one image per cell, after re-estimating each gene's value from the genes on neighbouring rings
images = gm.to_images(gm.reestimate(X, query, pixel, GRID), pixel, weight, GRID)
cell_type = adata.obs["cell_type"].astype(str).to_numpy()
np.savez_compressed(os.path.join(OUT, "genomaps.npz"), images=images.astype(np.float16), cell_type=cell_type)

# 5. figure: mean expression profile of every cell type, drawn as rings
types = sorted(np.unique(cell_type))
fig, axes = plt.subplots(1, len(types), figsize=(1.7 * len(types), 2.0))
for ax, t in zip(axes, types):
    img = gm.ring_image(X[cell_type == t].mean(0), pixel, weight, GRID)
    ax.imshow(img, cmap="magma", vmin=0, vmax=max(np.percentile(img, 99), 1e-6), interpolation="bilinear")
    ax.set_title(t, fontsize=7)
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "genomaps_by_cell_type.png"), dpi=200)
print("results written to", OUT)

"""Example 4 - mixture-to-reference map on spatial spots.
Estimate the cell-type composition of every spot of a breast cancer Visium section from a reference with
single-cell labels (Xenium, adjacent section), smooth the estimates between adjacent spots, and compare them
with the composition measured in the same spots on the adjacent section.

    python run_deconvolution_spatial.py   ->  results/deconvolution_spatial/
"""
import os

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import deconvolution as dc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "deconvolution")
OUT = os.path.join(HERE, "results", "deconvolution_spatial")
os.makedirs(OUT, exist_ok=True)

# 1. spots, reference cells, and the composition measured in every spot (used for evaluation only)
spots = ad.read_h5ad(os.path.join(DATA, "breast_visium_spots.h5ad"))
reference = ad.read_h5ad(os.path.join(DATA, "breast_xenium_reference.h5ad"))
truth = pd.read_csv(os.path.join(DATA, "breast_visium_proportions.csv"), index_col=0)
types = list(truth.columns)
labels = reference.obs["cell_type"].astype(str).to_numpy()
ref_expr = np.asarray(reference.X.toarray(), dtype=np.float64)
mixtures = np.asarray(spots.X.toarray(), dtype=np.float64)
print(f"reference {ref_expr.shape[0]} cells, {mixtures.shape[0]} spots, {mixtures.shape[1]} genes, {len(types)} cell types")

# 2. bank of reference pseudobulks with known compositions, and training mixtures
#    prior = expected composition of the tissue (here: the cell-type frequencies of the reference)
#    reference and spots were measured with one gene panel on adjacent sections, so genes are not rescaled
prior = np.array([(labels == t).mean() for t in types])
bank_expr, bank_comp, train_expr, train_comp = dc.build_bank(ref_expr, labels, types, prior)

# 3. untrained control: the same bank read by plain correlation, with no learning
measured = truth.to_numpy()
xy = spots.obsm["spatial"]
pearson = lambda a, b: np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
control = dc.untrained_control(bank_expr, bank_comp, mixtures)
control_row = dict(seed="untrained control", per_spot_r=pearson(control, measured),
                   mean_abs_error=np.abs(control - measured).mean())
print(f"untrained control: per-spot correlation with the measured composition {control_row['per_spot_r']:.3f}, "
      f"mean absolute error {control_row['mean_abs_error']:.3f}")

# 4. train (five random initialisations), then smooth the estimates between adjacent spots
rows = []
for seed in range(5):
    estimate, A = dc.train(bank_expr, bank_comp, train_expr, train_comp, mixtures, seed=seed, verbose=False)
    smoothed = dc.smooth_between_spots(estimate, xy)
    rows.append(dict(seed=seed, per_spot_r=pearson(estimate, measured), mean_abs_error=np.abs(estimate - measured).mean(),
                     per_spot_r_smoothed=pearson(smoothed, measured),
                     mean_abs_error_smoothed=np.abs(smoothed - measured).mean()))
    print(f"seed {seed}: per-spot correlation {rows[-1]['per_spot_r']:.3f}, mean absolute error {rows[-1]['mean_abs_error']:.3f}; "
          f"after smoothing {rows[-1]['per_spot_r_smoothed']:.3f}, {rows[-1]['mean_abs_error_smoothed']:.3f}")
    if seed == 0:                                               # keep the first run's estimate
        first = smoothed
accuracy = pd.DataFrame(rows)
print(f"mean over seeds: {accuracy['per_spot_r'].mean():.3f}; after smoothing {accuracy['per_spot_r_smoothed'].mean():.3f}")
agree = (first.argmax(1) == measured.argmax(1)).mean()
print(f"most abundant population agrees with the measured one in {100 * agree:.0f}% of the spots")

pd.concat([pd.DataFrame([control_row]), accuracy]).to_csv(os.path.join(OUT, "accuracy.csv"), index=False)
pd.DataFrame(first, index=truth.index, columns=types).round(4).to_csv(os.path.join(OUT, "estimated_proportions.csv"))

# 5. figure: the most abundant population of every spot, estimated and measured
colors = plt.get_cmap("tab20")(np.arange(len(types)))
seen = np.union1d(first.argmax(1), measured.argmax(1))
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
for ax, comp, title in ((axes[0], first, "estimated from the Visium spots"), (axes[1], measured, "measured on the adjacent section")):
    ax.scatter(xy[:, 0], -xy[:, 1], c=colors[comp.argmax(1)], s=9, linewidths=0)
    ax.set_title("most abundant population,\n" + title, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=colors[k], label=types[k].replace("_", " ")) for k in seen],
           loc="center right", fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 0.84, 1))
fig.savefig(os.path.join(OUT, "composition_maps.png"), dpi=200)
print("results written to", OUT)

"""Example 3 - mixture-to-reference map (deconvolution).
Estimate the cell-type composition of 12 bulk PBMC samples from a single-cell reference and compare it with
flow cytometry.

    python run_deconvolution.py      ->  results/deconvolution/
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
OUT = os.path.join(HERE, "results", "deconvolution")
os.makedirs(OUT, exist_ok=True)

# 1. annotated single-cell reference, bulk samples, measured proportions (used for evaluation only)
reference = ad.read_h5ad(os.path.join(DATA, "pbmc_reference.h5ad"))
bulk = ad.read_h5ad(os.path.join(DATA, "pbmc_bulk.h5ad"))
truth = pd.read_csv(os.path.join(DATA, "pbmc_bulk_proportions.csv"), index_col=0)
types = list(truth.columns)                                     # the six cell types measured by flow cytometry
labels = reference.obs["cell_type"].astype(str).to_numpy()
ref_expr = np.asarray(reference.X.toarray(), dtype=np.float64)
mixtures = np.asarray(bulk.X, dtype=np.float64)
print(f"reference {ref_expr.shape[0]} cells, {mixtures.shape[0]} bulk samples, {mixtures.shape[1]} genes")

# 2. bank of reference pseudobulks with known compositions, and training mixtures
#    prior = expected composition of the tissue (here: textbook proportions of blood mononuclear cells)
prior = pd.Series({"CD4+T": 0.40, "CD8+T": 0.20, "CD14+ Monocyte": 0.15, "CD19+ B": 0.10, "CD56+ NK": 0.10,
                   "Dendritic": 0.03})[types].to_numpy()
ref_expr = dc.match_gene_scale(ref_expr, mixtures)
bank_expr, bank_comp, train_expr, train_comp = dc.build_bank(ref_expr, labels, types, prior)

# 3. untrained control: the same bank read by plain correlation, with no learning
pearson = lambda a, b: np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
control = dc.untrained_control(bank_expr, bank_comp, mixtures)
control_row = dict(seed="untrained control", per_sample_r=pearson(control, truth.to_numpy()),
                   mean_abs_error=np.abs(control - truth.to_numpy()).mean())
print(f"untrained control: per-sample correlation with flow cytometry {control_row['per_sample_r']:.3f}, "
      f"mean absolute error {control_row['mean_abs_error']:.3f}")

# 4. train (five random initialisations) and estimate the compositions of the bulk samples
rows = []
for seed in range(5):
    estimate, A = dc.train(bank_expr, bank_comp, train_expr, train_comp, mixtures, seed=seed, verbose=False)
    rows.append(dict(seed=seed, per_sample_r=pearson(estimate, truth.to_numpy()),
                     mean_abs_error=np.abs(estimate - truth.to_numpy()).mean()))
    print(f"seed {seed}: per-sample correlation with flow cytometry {rows[-1]['per_sample_r']:.3f}, "
          f"mean absolute error {rows[-1]['mean_abs_error']:.3f}")
    if seed == 0:                                               # keep the first run's estimate and map
        first, first_map = estimate, A
accuracy = pd.DataFrame(rows)
print(f"mean over seeds: {accuracy['per_sample_r'].mean():.3f}")

pd.concat([pd.DataFrame([control_row]), accuracy]).to_csv(os.path.join(OUT, "accuracy.csv"), index=False)
pd.DataFrame(first, index=truth.index, columns=types).to_csv(os.path.join(OUT, "estimated_proportions.csv"))
np.savez_compressed(os.path.join(OUT, "attention_map.npz"), attention=first_map, bank_compositions=bank_comp,
                    samples=truth.index.to_numpy(str), cell_types=np.array(types))

# 5. figure: estimated against measured proportions
fig, ax = plt.subplots(figsize=(4.4, 4.4))
for k, t in enumerate(types):
    ax.scatter(truth[t], first[:, k], s=18, label=t)
ax.plot([0, 0.6], [0, 0.6], color="grey", lw=0.8)
ax.set_xlabel("measured proportion (flow cytometry)")
ax.set_ylabel("estimated proportion")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "estimated_vs_measured.png"), dpi=200)
print("results written to", OUT)

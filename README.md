# scMRL

**This repository holds the code behind the paper: it reproduces the paper's models and their core results on
the included examples. A more user-friendly package is under development and will be released here.**

![Fig. 1 of the paper](figures/fig1.png)

*Fig. 1 of the paper. (A) One question at three biological scales: which source relates to which target?
(B) One formulation: scMRL learns an attention map from sources (data space 1) to targets (data space 2), and
the estimate of each application is read from the map.*

scMRL describes three single-cell analyses with one operator: a row-stochastic attention map between
source elements and target elements,

    A = softmax( Q K^T / (sqrt(d) * tau) )

Each row of `A` is a probability distribution over targets. The three applications differ only in what the
queries `Q` and keys `K` encode and in the training objective.

| application | sources -> targets | what the map gives |
|---|---|---|
| gene-to-grid map (genoMap) | genes -> pixels of an image | a label-free gene layout; every cell becomes an image |
| developmental transition map | cell populations -> successor populations | a time ordering of cells and cell-to-cell transitions |
| mixture-to-reference map (deconvolution) | bulk samples or spots -> reference pseudobulks | cell-type composition of each mixture |

This folder contains the minimal code for the three applications and small examples: one for each
application, and a second deconvolution example on spatial spots.

## Layout

```
scMRL/
  model/
    attention.py        the shared operator (one function, used by all three applications)
    genomap.py          gene-to-grid map
    classifier.py       few-label classifiers used to test the genoMaps (example 1)
    trajectory.py       developmental transition map
    deconvolution.py    mixture-to-reference map
  data/                 example datasets (see "Example data")
  run_genomap.py        example 1
  run_trajectory.py     example 2
  run_deconvolution.py  example 3 (bulk samples)
  run_deconvolution_spatial.py  example 4 (spatial spots)
  results/              written by the examples
  figures/fig1.png      Fig. 1 of the paper (shown above)
```

## Running

Python 3.12 with the packages in `requirements.txt`. From this folder:

```
python run_genomap.py
python run_trajectory.py
python run_deconvolution.py
python run_deconvolution_spatial.py
```

Each script reads from `data/`, prints a short summary and writes to `results/<application>/`.
A GPU is used when available for examples 1, 3 and 4; example 2 runs on the CPU. The examples take one to
three minutes each on a workstation with one GPU.

## Expected output

Each script prints the numbers below (the last digit can differ between machines).

**Example 1, gene-to-grid map.** Genes on the same ring are more strongly co-expressed than genes on different
rings (mean absolute correlation 0.022 against 0.011). Test accuracy when a classifier is trained on 300
labelled cells, mean of five draws:

| | cell subtype | cell type |
|---|---|---|
| CNN on genoMaps | 0.729 | 0.952 |
| CNN on genoMaps, genes shuffled among the learned positions | 0.547 | 0.805 |
| MLP of the same size on expression vectors | 0.661 | 0.931 |

**Example 2, developmental transition map.** With and without the prior, the ordering runs from ductal cells
through Ngn3-expressing progenitors and pre-endocrine cells to the endocrine cell types. Direction correctness
against the known lineage (CBDir) is 0.50 without a prior and 0.58 with one starting cell.

**Example 3, mixture-to-reference map.** The per-sample correlation with flow cytometry is 0.531 for the
untrained control (the same reference bank read by plain correlation, with no learning) and 0.604 after
training (mean of five initialisations, 0.599 to 0.614).

**Example 4, mixture-to-reference map on spatial spots.** The per-spot correlation with the composition
measured on the adjacent section is 0.837 for the untrained control and 0.857 after training (mean of five
initialisations, 0.855 to 0.859). Smoothing the estimates between adjacent spots leaves it at 0.856 and lowers
the mean absolute error from 0.032 to 0.031. The most abundant population of a spot agrees with the measured
one in 83% of the spots (`composition_maps.png`).

Examples 1, 3 and 4 use subsets of the datasets used in the paper (example 4: all spots, one fifth of the
reference cells), so their numbers differ from the paper's; the comparisons point the same way. Example 2 uses
the complete pancreas dataset and gives the paper's values for it.

## Example data

The examples use subsets of public datasets so that the folder stays small.

| file | content | source |
|---|---|---|
| `data/genomap/breast_atlas_subset.h5ad` | raw counts of 4,996 cells (a random subset that keeps the cell-type proportions), all detected genes, with cell-type and subtype labels | breast cancer atlas, Wu et al. 2021 (GSE176078) |
| `data/trajectory/pancreas.h5ad` | spliced and unspliced counts of 3,696 cells for the 9,266 genes detected in at least 20 cells in both, with cluster labels and UMAP coordinates | pancreatic endocrinogenesis E15.5, Bastidas-Ponce et al. 2019 (GSE132188) |
| `data/deconvolution/pbmc_reference.h5ad` | library-size-normalised expression of 13,716 reference cells (20 % of every cell type) for 1,600 marker genes, with cell-type labels | 68k PBMC, Zheng et al. 2017 |
| `data/deconvolution/pbmc_bulk.h5ad` | 12 bulk PBMC samples, same 1,600 genes | Monaco et al. 2019 (GSE107011) |
| `data/deconvolution/breast_visium_spots.h5ad` | library-size-normalised expression of the 3,957 spots of one Visium section for the 307 genes of the Xenium panel, with spot coordinates | breast cancer, Janesick et al. 2023 (GSE243280) |
| `data/deconvolution/breast_xenium_reference.h5ad` | library-size-normalised expression of 33,272 reference cells (20 % of every cell type) of the adjacent Xenium section, same 307 genes, with cell-type labels | Janesick et al. 2023 |
| `data/deconvolution/breast_visium_proportions.csv` | proportions of 20 cell types in the 3,957 spots, counted from the Xenium cells of the adjacent section that fall in each spot | Janesick et al. 2023 |
| `data/deconvolution/pbmc_bulk_proportions.csv` | flow-cytometry proportions of six cell types in the 12 samples | Monaco et al. 2019 |

The marker genes of the PBMC example are the top-ranked genes of each cell type in a Wilcoxon test on the
reference (400 per type, 1,600 after removing duplicates).

## Using your own data

- genoMap: an AnnData object with raw counts in `X`.
- trajectory: an AnnData object with counts in `X` and in `layers["spliced"]`, `layers["unspliced"]`; an
  embedding and a per-cell score are needed only for the display and the prior.
- deconvolution: reference cells x genes (normalised expression, marker genes) with one label per cell, and
  mixtures x the same genes. An expected tissue composition can be passed as `prior`; without it, the bank
  compositions are drawn around the uniform composition only. The reference should keep the cell-type
  proportions of the atlas it comes from, because reference genes are rescaled to the mixtures before the bank
  is built. For spatial spots, coordinates are needed for the smoothing between adjacent spots and the display.

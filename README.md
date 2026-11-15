# scRelate

scRelate describes three single-cell analyses with one operator: a row-stochastic attention map between
source elements and target elements,

    A = softmax( Q K^T / (sqrt(d) * tau) )

Each row of `A` is a probability distribution over targets. The three applications differ only in what the
queries `Q` and keys `K` encode and in the training objective.

| application | sources -> targets | what the map gives |
|---|---|---|
| gene-to-grid map (genoMap) | genes -> pixels of an image | a label-free gene layout; every cell becomes an image |
| developmental transition map | cell populations -> successor populations | a time ordering of cells and cell-to-cell transitions |
| mixture-to-reference map (deconvolution) | bulk samples or spots -> reference pseudobulks | cell-type composition of each mixture |

This folder contains the minimal code for the three applications and one small example for each.

## Layout

```
scRelate/
  model/
    attention.py        the shared operator (one function, used by all three applications)
    genomap.py          gene-to-grid map
    trajectory.py       developmental transition map
    deconvolution.py    mixture-to-reference map
  data/                 example datasets (see "Example data")
  run_genomap.py        example 1
  run_trajectory.py     example 2
  run_deconvolution.py  example 3
  results/              written by the examples
```

## Running

Python 3.12 with the packages in `requirements.txt`. From this folder:

```
python run_genomap.py
python run_trajectory.py
python run_deconvolution.py
```

Each script reads from `data/`, prints a short summary and writes to `results/<application>/`.
A GPU is used when available for examples 1 and 3; example 2 runs on the CPU. Each example takes about
one minute on a workstation with one GPU.

## What each example does

**1. `run_genomap.py`.** Normalises the counts, keeps 6,400 highly variable genes and standardises each gene.
Genes (32-component embedding, one learned linear map) attend to the pixels of a 40 x 40 grid (fixed encoding
of the pixel's distance from the centre). The layout is trained without cell labels so that co-expressed genes
share a ring, then every gene is assigned one pixel and a weight.

- `layout.csv`: pixel, radius and weight of every gene
- `genomaps.npz`: one 40 x 40 image per cell
- `genomaps_by_cell_type.png`: mean profile of each cell type drawn as rings

Printed check: mean absolute correlation of gene pairs on the same ring (0.018) and on different rings (0.011).

**2. `run_trajectory.py`.** Groups cells into 10, 30 and 100 populations, builds for each population a change
signal (the part of its unspliced profile not explained by its spliced profile) and a state (its spliced
profile), and trains the attention between adjacent populations. From the three population maps it derives a
time ordering of all cells without a starting state, a cell-to-cell transition matrix, and displayed
directions without and with a prior (one starting cell chosen by transcriptome breadth).

- `transition_map.npz`: population maps, cell-level transitions, orderings, arrows
- `model.pt`: trained encoders
- `trajectory.png`: clusters, and ordering with directions without and with the prior

Printed check: the ordering runs Ductal (0.18) -> Ngn3 low (0.19) -> Ngn3 high (0.42) -> Pre-endocrine (0.66)
-> endocrine cell types (0.74 to 0.79) without any starting state.

**3. `run_deconvolution.py`.** Builds a bank of reference pseudobulks with known compositions and a set of
training mixtures from the single-cell reference, trains the attention from mixtures to the bank (five random
initialisations) and estimates the composition of 12 bulk samples. The measured proportions are used only to
score the result.

- `estimated_proportions.csv`: estimated composition of every sample (first initialisation)
- `accuracy.csv`: per-sample correlation with flow cytometry and mean absolute error, per initialisation
- `attention_map.npz`: the map from samples to reference pseudobulks, with the compositions of the pseudobulks
- `estimated_vs_measured.png`

Printed check: mean per-sample correlation 0.60 on the example reference. With the full reference
(68,579 cells) the same code gives 0.66, the value reported in the paper.

## Example data

The examples use subsets of public datasets so that the folder stays small.

| file | content | source |
|---|---|---|
| `data/genomap/breast_atlas_subset.h5ad` | raw counts of 4,996 cells (a random subset that keeps the cell-type proportions), all detected genes, with cell-type labels | breast cancer atlas, Wu et al. 2021 (GSE176078) |
| `data/trajectory/pancreas.h5ad` | spliced and unspliced counts of 3,696 cells for the 9,266 genes detected in at least 20 cells in both, with cluster labels and UMAP coordinates | pancreatic endocrinogenesis E15.5, Bastidas-Ponce et al. 2019 (GSE132188) |
| `data/deconvolution/pbmc_reference.h5ad` | library-size-normalised expression of 13,716 reference cells (20 % of every cell type) for 1,600 marker genes, with cell-type labels | 68k PBMC, Zheng et al. 2017 |
| `data/deconvolution/pbmc_bulk.h5ad` | 12 bulk PBMC samples, same 1,600 genes | Monaco et al. 2019 (GSE107011) |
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
  is built.

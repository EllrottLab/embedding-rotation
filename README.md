


# Setup

## Install embedding kit
```
pip install embkit
```
---

# Data Prep

## Download TCGA RNASeq

Go to https://bmeg.io and obtain a credentials file (under the Analyze -> Access menu)

You'll get an example command command line that looks something like 

```bash
echo '{"OauthEmail":"myemail@gmail.com","OauthAccessToken":"some_long_code","OauthExpires":1775794969} ' > bmeg_credentials.json
```

Run the RNA seq data fetching script
```bash
./prep/tcga-rna-fetch-convert.py
```

---

# Figure 1: Model and experiment outline
## Panel 1: VAE model alignment example
(no code associated with this, will probably be hand drawn)

---

# Figures 2: Performance analysis : PanCancer Gene imputation
### Gene split models
The gene split models are used for Figure 2. To generate them:
```bash
nextflow build_gene_split_models.nf --outdir  models/genesplit/
```

Generate performance statistics (for decode and nodecode) by running
- [`Figure_1_pancan_performance.py`](notebooks/Figure_1_pancan_performance.py)
- [`genesplit_alignment_learning_curve.py`](notebooks/genesplit_alignment_learning_curve.py)

as shown below. Note this may take some time.
```bash
./notebooks/Figure_1_pancan_performance.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models/genesplit \ # models dir (default)
    -s 42 123 456 789 101112 \ # seeds (default)
    -a 400 \ # anchors for Procrustes alignment (default: 100)
    -o ../results \ # output directory (default)
    --nodecode \ # Recommended: Also evaluate without decoding
```

```bash
./notebooks/genesplit_alignment_learning_curve.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models/genesplit \ # models dir (default)
    -se 42 123 456 789 101112 \ # seeds (default)
    -rp 30 \ # anchor sampling repeats (default)
    -rg range(10,100,5) + range(100,950,50) \ # anchor counts to evaluate (default)
    -sr False \ # save rotation in JSON (default)
    -o ../results/tcga_genesplit_alignment_learning_curve.json \ # outfile (default)
```

## Panel 1: RMSD & subtype recognition (pan cancer) vs dimensions of VAE

The necessary RMSD .tsv(s) and BA .json(s) are generated using [`Figure_1_pancan_performance.py`](notebooks/Figure_1_pancan_performance.py). To create this figure, run cells in section 2.1 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:

#### Regular (Raw vs Embedded, Rotated, Decoded):
```bash
./figures/fig21_rmsd_recognition_by_dim.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -j ../results/tcga_genesplit.{d}.json \ # json (default)
    -t ../results/tcga_genesplit_rmsd.{d}.tsv \ #tsv (default)
    -o ../figures/fig21_rmsd_recognition_by_dim.svg \ # output (default)
    --savestats \ # Optional: save summary stats
```
#### Nodecode (Embedded vs Embedded, Rotated):
```bash
./figures/fig21_rmsd_recognition_by_dim.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -j ../results/tcga_genesplit_nodecode.{d}.json \ # json (default)
    -t ../results/tcga_genesplit_rmsd.{d}.tsv \ #tsv (default)
    -o ../figures/fig21_rmsd_recognition_by_dim_nodecode.svg \ # output (default)
    --nodecode \ # NO DECODE JSON PASSED
    --savestats \ # Optional: save summary stats

```

## Panel 2: Accuracy vs # of anchors (samples) used for rotational alignment

The necessary .json is generated using [`genesplit_alignment_learning_curve.py`](notebooks/genesplit_alignment_learning_curve.py). To create this figure, run cells in section 2.2 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:


#### By-dim figure:
```bash
./figures/fig22_accuracy_by_anchor.py \
    -j ../results/tcga_genesplit_alignment_learning_curve.json \ # json (default)
    -o ../figures/fig22_accuracy_by_anchor.svg \ # output path (default)
    --savestats \ # Optional: save summary stats
```
#### Mean figure:
```bash
./figures/fig22_accuracy_by_anchor.py \
    -j ../results/tcga_genesplit_alignment_learning_curve.json \ # json (default)
    -o ../figures/fig22_accuracy_by_anchor.svg \ # output path (concats *_mean.svg)
    --meanfig \ # generate mean plot instead of by-dim
    --savestats \ # Optional: save summary stats
```
## Panel 3: Demonstrate per cancer RMSD and molecular subtype recognition (using best dimension from previous panel)

The necessary result files (RMSD TSVs, transfer/set1comp/nodecode JSONs) are generated using [`Figure_1_pancan_performance.py`](notebooks/Figure_1_pancan_performance.py).  This figure also requires Table S4 (CSV format) at `../data/S4.csv`. To fetch this as `.xlsx`, reference Table S4 in [***Classification of non-TCGA cancer samples to TCGA molecular subtypes using compact feature sets***](https://doi.org/10.1016/j.ccell.2024.12.002), or run the following bash command to download directly.
```bash
wget -O ./data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx
```

To create this figure, run cells in section 2.3 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:

```bash
./figures/fig23_rmsd_recognition_by_cancer.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -r ../results \ # results directory containing json and tsv files (default)
    -o ../figures/fig23_rmsd_recognition_by_cancer.svg \ # output (default)
    -m f1 \ # metric (default: f1; choices: f1, recall)
    -s ../data/S4.csv \ # path to Table S4 CSV (default)
    -p original \ # x-axis grouping: original (Original Diagnosis) or top (Top Data Type) (default: original)
    --savestats \ # Optional: save summary stats
```

## Panel 4: Per-gene reconstruction difference across model dimensions

The necessary gene reconstruction TSVs are generated using [`Figure_1_pancan_performance.py`](notebooks/Figure_1_pancan_performance.py). To create this figure, run cells in section 2.4 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:


```bash
./figures/fig24_reconstruction_performance.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -t ../results/tcga_genesplit_gene_reconstruction.{d}.tsv \ # tsv template (default)
    -o ../figures/fig24_reconstruction_performance.svg \ # output (default)
```

---

# Figure 3: Cross cohort transformation

## Panel 1: molecular subtype recogntion vs number of anchor genes
## Panel 2: UMAP of TCGA BRCA vs MetaBric UMAP before and after rotation
## Panel 3: Sankey 
Left: TCGA Value, Center: Embedding based prediction, Right: decoded based prediction

---

# Figure 4: Cross data modailty transformation
## Panel 1: RMSD vs Class recognition across classes
## Panel 2: RNA -> RPPA Train FNN vs rotation matrix across cancer types and training set sizes
## Panel 3: Sankey Methylation -> RNA -> RPPA



# Other notes

## Build all models

(note: you will need all data to run this. We might want to refactor this to be several sub-workflows 
that handle each of the data-types seperately)

```
nextflow build_models.nf --outdir models
```

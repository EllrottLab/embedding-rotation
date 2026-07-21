


# Setup

## Install embedding kit
```
pip install embkit
```
---

# Data Prep

## Download TCGA RNASeq

Go to https://bmeg.io and obtain a credentials file (under the Analyze -> Access menu)

You'll get an example command command line that looks something like:

```bash
echo '{"OauthEmail":"myemail@gmail.com","OauthAccessToken":"some_long_code","OauthExpires":1775794969} ' > bmeg_credentials.json
```

Run the RNA seq data fetching script:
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
The gene split and betascan models are used for Figure 2. To generate them:
```bash
nextflow build_gene_split_models.nf --outdir  models/genesplit/
nextflow build_betascan_models.nf --outdir models/betascan/ --genesplit_dir data/genesplit/
```

Generate performance statistics (for decode and nodecode) by running
- [`Figure_1_pancan_performance.py`](scripts/Figure_1_pancan_performance.py)
- [`genesplit_alignment_learning_curve.py`](scripts/genesplit_alignment_learning_curve.py)
- [`prepare_betascan_data.py`](scripts/prepare_betascan_data.py)

as shown below. Note this may take some time.
```bash
./scripts/Figure_1_pancan_performance.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models/genesplit \ # models dir (default)
    -s 42 123 456 789 101112 \ # seeds (default)
    -a 400 \ # anchors (default: 400)
    -o ../results/gene_split \ # output directory (default)
    --nodecode # Recommended: Also evaluate without decoding
```

```bash
./scripts/genesplit_alignment_learning_curve.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models/genesplit \ # models dir (default)
    -se 42 123 456 789 101112 \ # seeds (default)
    -rp 30 \ # anchor sampling repeats (default)
    -rg range(10,100,5) + range(100,950,50) \ # anchor counts to evaluate (default)
    -sr False \ # save rotation in JSON (default)
    -o ../results/gene_split/tcga_genesplit_alignment_learning_curve.json # outfile (default)
```

```bash
./scripts/prepare_betascan_data.py \
    -s 42 123 456 789 101112 \ # seeds (default)
    -b 0 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1 \ # betas (default)
    -d 512 \ # dim (default, must match nf)
    -m ../models/betascan \ # models dir (default)
    -g ../models/genesplit \ # gene split data dir (default)
    -a 400 \ # anchors (default: 400)
    -o ../results/beta_scan # output directory (default)
```

## Panel 1: RMSD & subtype recognition (pan cancer) vs dimensions of VAE

The necessary RMSD .tsv(s) and BA .json(s) are generated using [`Figure_1_pancan_performance.py`](scripts/Figure_1_pancan_performance.py). To create this figure, run cells in section 2.1 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:

#### Regular (Raw vs Embedded, Rotated, Decoded):
```bash
./figures/fig21_rmsd_recognition_by_dim.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -j ../results/gene_split/tcga_genesplit.{d}.json \ # json (default)
    -t ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv \ #tsv (default)
    -o ../figures/fig21_rmsd_recognition_by_dim.svg \ # output (default)
    --savestats \ # Optional: save summary stats
```
#### Nodecode (Embedded vs Embedded, Rotated):
```bash
./figures/fig21_rmsd_recognition_by_dim.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -j ../results/gene_split/tcga_genesplit_nodecode.{d}.json \ # json (nodecode variant; not the default path, pass explicitly)
    -t ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv \ #tsv (default)
    -o ../figures/fig21_rmsd_recognition_by_dim_nodecode.svg \ # output (default)
    --nodecode \ # NO DECODE JSON PASSED
    --savestats \ # Optional: save summary stats

```

## Panel 2: Accuracy vs # of anchors (samples) used for rotational alignment

The necessary .json is generated using [`genesplit_alignment_learning_curve.py`](scripts/genesplit_alignment_learning_curve.py). To create this figure, run cells in section 2.2 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:

```bash
./figures/fig22_accuracy_by_anchor.py \
    -j ../results/gene_split/tcga_genesplit_alignment_learning_curve.json \ # json (default)
    -o ../figures/fig22_accuracy_by_anchor.svg \ # output path (default)
    -d 512 \ # dim to highlight; all other dims drawn at lower alpha (default: None, no highlight)
    -y 0.375 0.75 \ # y-axis limits, low high (default)
    --savestats \ # Optional: save summary stats
```
## Panel 3: Demonstrate per cancer RMSD and molecular subtype recognition (using best dimension from previous panel)

The necessary result files (RMSD TSVs, transfer/set1comp/nodecode JSONs) are generated using [`Figure_1_pancan_performance.py`](scripts/Figure_1_pancan_performance.py).  This figure also requires Table S4 (CSV format) at `../data/S4.csv`, reference Table S4 in [***Classification of non-TCGA cancer samples to TCGA molecular subtypes using compact feature sets***](https://doi.org/10.1016/j.ccell.2024.12.002). The script should automatically fetch this file. If this fails, run the following bash command to download directly:
```bash
wget -O ./data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx
```

To create this figure, run cells in section 2.3 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:

```bash
./figures/fig23_rmsd_recognition_by_cancer.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -r ../results/gene_split/ \ # results dir containing json and tsv files (default)
    -o ../figures/fig23_rmsd_recognition_by_cancer.svg \ # output (default)
    -m f1 \ # metric (default: f1; choices: f1, recall)
    -s ../data/S4.csv \ #Table S4 CSV path (default)
    --savestats \ # Optional: save summary stats
```

## Panel 4: Per-gene reconstruction difference across model dimensions

The necessary gene reconstruction TSVs are generated using [`Figure_1_pancan_performance.py`](scripts/Figure_1_pancan_performance.py). To create this figure, run cells in section 2.4 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:


```bash
./figures/fig24_reconstruction_performance.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -t ../results/gene_split/tcga_genesplit_gene_reconstruction.{d}.tsv \ # tsv template (default)
    -o ../figures/fig24_reconstruction_performance.svg \ # output (default)
```

## Panel 5: Beta scan — subtype recognition and RMSD vs β (beta-VAE regularization)

The necessary result files (nodecode JSON/RMSD TSVs per β) are generated using [`prepare_betascan_data.py`](scripts/prepare_betascan_data.py) (see command above). To create this figure, run cells in section 2.5 of [`benchmarking_figures.ipynb`](figures/benchmarking_figures.ipynb) or, identically:

```bash
./figures/fig_betascan.py \
    -r ../results/beta_scan \ # results dir (default)
    -m ../models/betascan/gene_split_42.set1.{beta}.{dim}.model.latent_mu.tsv \ # latent mu tsv template (default)
    -o ../figures/fig_betascan.svg \ # output (matches notebook's save location; script's own default if -o is omitted is <results-dir>/fig_betascan.svg)
```

---

# Figure 3: Cross cohort transformation

The necessary `<transformation>_alignment_learning_curve.json` files (used by Panel 1) are generated using [`metabric_alignment_learning_curve.py`](../scripts/metabric_alignment_learning_curve.py), as shown below. Note this may take some time.
```bash
./scripts/metabric_alignment_learning_curve.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models \ # models dir (default)
    -t tcga>meta \ # transformation (tcga>meta(default), meta>tcga)
    -rp 30 \ # anchor sampling repeats (default)
    -rg range(10,100,5) + range(100,950,50) \ # anchor counts to evaluate (default)
    -sr False \ # save rotation in JSON (default)
    -se 42 \ # seed (default)
    -o ../results/cross_cohort/transformation_alignment_learning_curve.json \ # outfile (default)
    --brca \ # Optional: BRCA-only, needed for the BRCA-subset columns in Panel 1
```

## Panel 1: Accuracy vs # of anchors (samples) used for rotational alignment
To create this figure, run cells in section 3.1 of [`cross_cohort_figures.ipynb`](figures/cross_cohort_figures.ipynb) or, identically:
```bash
./figures/fig22_accuracy_by_anchor.py \
    --grid \ # produce the 3.1 2x2 grid (TCGA<->METABRIC x All/BRCA)
    -r ../results/cross_cohort \ # results dir, expects <tcga>meta,meta>tcga>_alignment_learning_curve[_brca].json (default)
    --dims 1024 1024 768 128 \ # per-panel highlight dims: tcga-meta, tcga-meta-brca, meta-tcga, meta-tcga-brca (default)
    -y 0.4 0.84 \ # y-axis limits (default with --grid)
    -o ./fig31.svg \ # output (default with --grid)
    --savestats \ # Optional: save summary stats (all four panels)
```
## Panel 2: UMAP of TCGA BRCA vs MetaBric UMAP before and after rotation
To create this figure, run cells in section 3.2 of [`cross_cohort_figures.ipynb`](figures/cross_cohort_figures.ipynb) or, identically:
```bash
./figures/fig32_umap_alignment.py \
    -d 512 \ # dim (default)
    -m ../models/allmodels \ # models dir (default)
    -c None \ # anchor count (default: None -> All)
    -o ./fig32_umap_alignment.svg \ # output (default)
```
## Panel 3: Sankey (TCGA true value, Embedding based prediction, Decoded based prediction)
The necessary cross-cohort predictions are generated using [`cross_cohort_prediction.py`](../scripts/cross_cohort_prediction.py). To create this figure, run cells in section 3.3 of [`cross_cohort_figures.ipynb`](figures/cross_cohort_figures.ipynb) or, identically:
```bash
./figures/fig33_transform_prediction_sankey.py \
    -a 100 \ # anchors for rotation (default)
    -d 512 \ # dim (default)
    -m ../models/allmodels \ # models dir (default)
    -t meta>tcga \ # transformation (tcga>meta, meta>tcga(default))
    -o ./fig33_transform_prediction_sankey.svg \ # output (default)
    --brca \ # Optional: BRCA-only TCGA model + normalization (matches the notebook's 3.3 call)
    --savestats \ # Optional: save summary stats
```

---

# Figure 4: Cross data modailty transformation
#### **Note:** Cross modality transformation scripts are resource intensive, largely due to large HM450 file size (40+ GB). Ensure sufficeint VRAM when running [`Figure_4_crossmod_performance.py`](../scripts/Figure_4_crossmod_performance.py), [`Figure_4_crossmod_ffnn.py`](../scripts/Figure_4_crossmod_ffnn.py), and [`cross_modality_prediction.py`](../scripts/cross_modality_prediction.py). While the code to generate the figures exists in [`cross_modality_figures.ipynb`](figures/cross_modality_figures.ipynb), it is reccomended that the scripts to generate the figures, specifically 4.3, are allocated sufficient VRAM and ran via CLI.

## Panel 1: RMSD vs Class recognition across classes
The necessary files are generated using  [`Figure_4_crossmod_performance.py`](../scripts/Figure_4_crossmod_performance.py). To create this figure, please run cells in section 4.1 of [`cross_modality_figures.ipynb`](figures/cross_modality_figures.ipynb) or, identically:
```bash
./figures/fig41_cross_modality.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -t None \ # transform dim (default: None -> choose best BA per transformation)
    -r ../results_crossmodality \ # results dir (default)
    -o ./fig41_cross_modality.svg \ # output (default)
    --savestats \ # Optional: save summary stats
```
## Panel 2: RNA -> RPPA Train FNN vs rotation matrix across cancer types and training set sizes
The necessary files are generated using [`Figure_4_crossmod_ffnn.py`](../scripts/Figure_4_crossmod_ffnn.py). This takes a while. To create this figure, please run cells in section 4.2 of [`cross_modality_figures.ipynb`](figures/cross_modality_figures.ipynb) or, identically:
```bash
./figures/fig42_ffnn_comparison.py \
    -r ../results/cross_modality/ \ # results dir (default)
    -o ./fig42_ffnn_comparison.svg \ # output (default)
    --savestats \ #Optional: save summary stats
```

## Panel 3: Sankey Methylation -> RNA -> RPPA
To create this figure, run cells in section 4.3 of [`cross_cohort_figures.ipynb`](figures/cross_cohort_figures.ipynb) or, preferably:
```bash
./figures/fig43_transform_modality_sankey.py \
    -a 400 \ # anchors (default)
    -d 512 \ # dim (default)
    -m ../models/allmodels \ # models dir (default)
    -t both \ # transformation (meth>rppa, rppa>meth, both(default))
    -o "./fig43_sankey_{t}.svg" \ # default output ({t} replaced by transformation)
    --savestats \ #Optional: save summary stats
```


# Other notes

## Build all models

Note this is several sub-workflows that handle each of the data-types seperately.

```
nextflow build_models.nf --outdir models
```

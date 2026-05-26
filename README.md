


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

Generate performance statistics (for decode and nodecode). Note that genesplit_alignment_learning_curve.py may take some time to run.
```bash
./notebooks/Figure_1_pancan_performance.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models/genesplit \ # models dir (default)
    -r gene_split_ \ # model filename root (default)
    -s 42 123 456 789 101112 \ # seeds (default)
    --sets 1 2 \ # sets (default)
    --nodecode \ # Optional but Recommended: Also evaluate without decoding
```

```bash
./notebooks/genesplit_alignment_learning_curve.py \
    -d 64 128 256 512 768 1024 1280 \ # dims (default)
    -m ../models/genesplit \ # models dir (default)
    -r gene_split_ \ # model filename root (default)
    -s 42 123 456 789 101112 \ # seeds (default)
    --sets 1 2 \ # sets (default)
    -rp 30 \ # anchor sampling repeats (default)
    -cf ../results/tcga_genesplit_alignment_learning_curve.json \ # checkpoint/out file (default)
    --resume \ # Optional: resume from checkpoint (if it exists)
```
## Panel 1: RMSD & subtype recognition (pan cancer) vs dimensions of VAE

The necessary RMSD .tsv(s) and BA .json(s) are generated using ```Figure_1_pancan_performance.py```.

To generate, run cells in section 2.1 of ```figures/benchmarking_figures.ipynb``` or, identically:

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

The necessary .json is generated using ```notebooks/genesplit_alignment_learning_curve.py```. 

To generate, run cells in section 2.2 of ```figures/benchmarking_figures.ipynb``` or, identically (two runs to match notebook output):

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

The necessary RMSD .tsv(s) and BA .json(s) are generated using ```Figure_1_pancan_performance.py```. **Note:** Please replace ```<best_dim>``` with the best model size (dim) determined above. While multiple dims are supported, a single, best_dim is the intended use.

To generate, run cells in section 2.3 of ```figures/benchmarking_figures.ipynb``` or, identically: 

```bash
./figures/fig23_rmsd_recognition_by_cancer.py \
    -d <best_dim> \ # dim (default: 64 128 256 512 768 1024 1280)
    -j ../results/tcga_genesplit.{d}.json \ # json (default)
    -t ../results/tcga_genesplit_rmsd.{d}.tsv \ # tsv (default)
    -o ../figures/fig23_rmsd_recognition_by_cancer.svg \ # output (default)
    -m f1 \ # metric (default: f1; choices: f1, recall)
    --savestats \ # Optional: save summary stats
```

## Panel 4: Example based best and worst reconstructed values from single samples

The necessary RMSD .tsv(s) and BA .json(s) are generated using ```Figure_1_pancan_performance.py```. **Note:** Please replace ```<best_dim>``` with the best model size (dim) determined above. While multiple dims are supported, a single, best_dim is the intended use.

To generate, run cells in section 2.4 of ```figures/benchmarking_figures.ipynb``` or, identically:

#### Raw UMAP (default):
```bash
./figures/fig24_reconstruction_performance.py \
    -d <best_dim> \ # dim (default: 64 128 256 512 768 1024 1280)
    -t ../results_single_rmsd/tcga_genesplit_rmsd.{d}.tsv \ # tsv template (default)
    -u ../data/tcga.tumor.hugo.tsv \ # raw data (default)
    --mode both \ # choices: table, figure, both (default: both)
    --save \ # Optional: save outputs (figure + table when mode both)
    --show \ # Optional: show/print stat outputs
    -of ../figures/fig24_reconstruction_performance.svg \ # Optional: override path
    -ot ../benchmarking_stats/fig24_reconstruction_performance.tsv \ # Optional: override path
```
#### Embedded UMAP (replace < >):
```bash
./figures/fig24_reconstruction_performance.py \
    -d <best_dim> \ # dim (default: 64 128 256 512 768 1024 1280)
    -t ../results_single_rmsd/tcga_genesplit_rmsd.{d}.tsv \ # tsv template (default)
    -u ../models/genesplit/gene_split_<seed>.set<set>.<dim>.model.latent_mu.tsv \ # embedded data (mu)
    --embedded \ # flag: pass embedded/latent stats
    --mode both \ # choices: table, figure, both (default: both)
    --save \ # Optional: save outputs
    --show \ # Optional: show/print stat outputs
    -of ../figures/fig24_reconstruction_performance<seed_set_dim>.svg \ # Optional: override path 
    -ot ../benchmarking_stats/fig24_reconstruction_performance<seed_set_dim>.tsv \ # Optional: override path 
```

#### **NOTE:** For a paneled UMAP figure across all dims and seeds, see the commented  cell in section 2.4 of ```figures/benchmarking_figures.ipynb```.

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

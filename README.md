

<h1 align="center">Embedding Rotation</h1>
<h2 align="center">Alignment of embedding spaces using linear transformation to enable multi-modal cancer data projection</h2>

# Table of Contents
- [Introduction](#introduction)
- [Install](#install)
- [Data Availability & Setup](#data-availability--setup)
- [Model Availability](#model-availability)
  - [Building Models](#building-models)
  - [Cross-Modality Matrix Embeddings](#cross-modality-matrix-embeddings)
- [Experiment Table](#experiment-table)
- [Running All Stages](#running-all-stages)
- [License](#license)
- [Maintainers](#maintainers)

---
# Introduction

This repository contains code/pipelines to learn deterministic transformations that map one embedding space onto another.

Each alignment transform is composed of an orthogonal rotation, uniform scaling, and translation. Because these preserve relative distances and angles between points in the latent space, the autoencoder‑based framework can simultaneously perform alignment, batch correction, and signal imputation across disparate omics modalities. 

We validate the approach on publicly available multi-platform transcriptomic datasets. The results suggest that rotation-based inter-embedding mappings provide a principled, generalizable strategy for harmonizing heterogeneous high‑dimensional biological data.

- The pipelines here reproduce the results within the preprint of this work: **[https://doi.org/10.64898/2026.12.16.774647](https://doi.org/10.64898/2026.12.16.774647)**

- Built on **[Embedding Kit](https://github.com/embedding-kit/embedding-kit)**.

# Install
## Install Python Dependencies
The [environment.yml](environment.yml) creates the `embedding-rotation` conda/mamba env with Python 3.10 and Nextflow, then installs [Embedding Kit v.0.5.](https://github.com/embedding-kit/embedding-kit/tree/v0.5) and the pinned Python packages in [requirements.txt](requirements.txt):
```bash
mamba env create -f environment.yml   
mamba activate embedding-rotation
```
> **Note:** `torch==2.10.0+cu126` is pinned since `torch_sparse` (needed by BulkFormer), only has wheels for specific torch/CUDA pairs. If your driver needs a different CUDA version, install matching [PyTorch build](https://pytorch.org/get-started/previous-versions/) and the `torch_sparse`/`torch_scatter` wheels from [here](https://data.pyg.org/whl/) after creating the env.

## Install R Dependencies (MBatch)
Required only for the [MBatch EBN+](https://github.com/MD-Anderson-Bioinformatics/BatchEffectsPackage/tree/2024-05-29-1000) baseline ([`tcga_to_meta_mbatch.py`](scripts/tcga_to_meta_mbatch.py)). Requires R 4.4.2. Note this installs into the personal R library, not the conda/mamba env.
```bash
module load R/4.4.2   # HPC w/ env modules; otherwise use R 4.4.2 install
Rscript requirements.R
```

# Data Availability & Setup

All TCGA modalities (RNA, RPPA, HM450) are primary tumor samples only, one sample per patient. Though data appears to be provided via GitLFS, this is not yet available.

[`run_setup.sh`](run_setup.sh) fetches and prepares all data from [GDC](https://gdc.cancer.gov/developers/gdc-application-programming-interface-api), [BMEG](https://bmeg.io), and [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric), then checks it with [`test_fetch.py`](prep/test_fetch.py) and builds the TCGA RNA ∩ RPPA ∩ HM450 sample index ([`build_tcga_isect_index.py`](scripts/build_tcga_isect_index.py)). Each step and its expected outputs are described in [prep/README.md](prep/README.md), provided as a reference if automated setup fails.

Setup also clones [BulkFormer](https://github.com/KangBoming/BulkFormer) into `external/`, fetches its resources from [Zenodo](https://zenodo.org/records/15744294) (~120 MB), and fetches its five checkpoints from Google Drive via `gdown` (1.45 GB). If `gdown` fails, download the five `bulkformer_<scale>.pt` files listed in [`run_setup.sh`](run_setup.sh) by hand into `external/BulkFormer/model/` and rerun. Setup then builds `data/provgigapath_embeddings_with_metadata.parquet` with [`build_provgigapath_parquet.py`](scripts/build_provgigapath_parquet.py), which fetches 10,537 slide-level files (around 450MB) from the Waldron Lab image-features bucket and joins them to the [Xena TCGA survival table](https://xenabrowser.net/datapages/?dataset=Survival_SupplementalTable_S1_20171025_xena_sp) via patient barcode (this is the `gigapath` source). Set `FETCH_GIGAPATH=1` to also pull the Prov-GigaPath tile embeddings (141 GB) into `data/gigapath_tile_embeddings/` with [`extract_gigapath_tile_embeddings.py`](scripts/extract_gigapath_tile_embeddings.py); needed only for `gigapath_attn` source.

## Manual Prerequisites
Two files must be in place before running setup.

**Cancer-type labels** (`data/gdan_labels.tsv`): Download `gdan_labels.tsv` from the [CCG-TMP-2022 publication page](https://gdc.cancer.gov/about-data/publications/CCG-TMP-2022) using the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool), and save it to a new directory, `data/`. The file has 2 tab-separated columns and no header: 
- A 12-character TCGA patient barcode 
- A `<TISSUE>_<subtype>` label (e.g. `TCGA-RZ-AB0B	UVM_1`). 

**BMEG credentials** (`bmeg_credentials.json`): TCGA RNA-seq is pulled from [BMEG](https://bmeg.io), which requires a credentials file available for request from the [BMEG Access Menu](https://bmeg.io/analyze/access). You'll receive a command resembling the following, which should be run from the repo root:
```bash
echo '{"OauthEmail":"myemail@gmail.com","OauthAccessToken":"some_long_code","OauthExpires":another_code} ' > bmeg_credentials.json
```

## Setup
Setup runs as one CPU job (24 h, 32 GB). Set cluster settings first (all options at the top of [`scripts/slurm_common.sh`](scripts/slurm_common.sh)):
```bash
export GPU_PARTITION=<gpu partition> CPU_PARTITION=<cpu partition> SLURM_ACCOUNT=<account>
export R_MODULE=<R module>    # If cluster loads R via modules; otherwise R on PATH
./run_setup.sh --test # print the job without submitting
./run_setup.sh
```
Without Slurm, activate the `embedding-rotation` env and run `./run_setup.sh --local`. Steps whose outputs already exist are skipped, so an interrupted run can be resubmitted to resume.

# Model Availability
Trained models are on the [Embedding Rotation Zenodo](https://zenodo.org/communities/embedding-rotation/), one record per experiment (table below). To download them during setup, set `FETCH_MODELS` when running [`run_setup.sh`](run_setup.sh):
```bash
FETCH_MODELS=all ./run_setup.sh                          # every archive (~300 GB)
FETCH_MODELS=cross_cohort,seed_rotation ./run_setup.sh   # only the archives you need
```
Each archive is checked against its md5 and extracted into `models/`. To download by hand, grab the `.tar` from its record and run `tar -xf <archive>.tar` from the repo root. With either approach, then run `run_build.sh`. Finished models are skipped, and it regenerates the gene split inputs and betascan latent means, which are not in the archives. Models can also be built from scratch with their builders (see [Building Models](#building-models)).

> **Note:** GigaPath attention-MIL (`gigapath_attn`) fetch updates are pending. Until then, build them with `FETCH_GIGAPATH=1` (see [Data Availability & Setup](#data-availability--setup)).

**Model name format**: `<Source>-[Subset]-<Modality>-<AE|VAE>-<Latent Dim>-[Seed]-[Variable]`, e.g. `TCGA-RNA-AE-512`.

| Model | Experiment | Count | Model Builder | Zenodo Archive |
|-|-|-|-|-|
| `TCGA-RNA-AE-<dim>` | Cross-modality | 7 | [build_models_tcga_pancancer.nf](builders/build_models_tcga_pancancer.nf) | [cross_modality](https://doi.org/10.5281/zenodo.25507345) |
| `TCGA-RPPA-AE-<dim>` | Cross-modality | 7 | [build_models.nf](builders/build_models.nf) | [cross_modality](https://doi.org/10.5281/zenodo.25507345) |
| `TCGA-METH-AE-<dim>` | Cross-modality | 7 | [build_models.nf](builders/build_models.nf) | [cross_modality](https://doi.org/10.5281/zenodo.25507345) |
| `TCGA-BRCA-RNA-AE-<dim>` | Cross-cohort | 7 | [build_models.nf](builders/build_models.nf) | [cross_cohort](https://doi.org/10.5281/zenodo.25506389) |
| `META-RNA-AE-<dim>` | Cross-cohort | 7 | [build_models.nf](builders/build_models.nf) | [cross_cohort](https://doi.org/10.5281/zenodo.25506389) |
| `TCGA-BRCA-RNA-AE-<dim>-<seed>` | Seed rotation | 35 | [build_seed_models.nf](builders/build_seed_models.nf) | [seed_rotation](https://doi.org/10.5281/zenodo.25507534) |
| `TCGA-SET<A\|B>-RNA-AE-<dim>-<seed>` | Gene split | 70 | [build_gene_split_models.nf](builders/build_gene_split_models.nf) | [gene_split](https://doi.org/10.5281/zenodo.25507800) |
| `TCGA-SET<A\|B>-RNA-VAE-512-<seed>-B<β>` | Betascan | 80 | [build_betascan_models.nf](builders/build_betascan_models.nf) | [betascan](https://doi.org/10.5281/zenodo.25507926) |
| `TCGA-SET<A\|B>-RNA-AE-512-<seed>-O<pct>` | Imputation | 250 | [build_impute_models.nf](builders/build_impute_models.nf) | [imputation_O10 … imputation_O90](https://doi.org/10.5281/zenodo.25508028) |

`META` = METABRIC, `METH` = HM450 methylation, `SET<A|B>` = gene-split half, `B<β>` = KL weight, `O<pct>` = gene overlap %.

## Building Models
Each Nextflow builder above can be run on its own. Intermediate information is saved, and completed models are skipped, so interrupted builds can be rerun safely. From the repo root, with the `embedding-rotation` env active:

```bash
nextflow run builders/build_models.nf --outdir models/allmodels/ # RNA, RPPA, HM450
nextflow run builders/build_models_tcga_pancancer.nf --outdir models/allmodels/
nextflow run builders/build_seed_models.nf --outdir models/seed_models/
nextflow run builders/build_gene_split_models.nf --outdir models/genesplit/
nextflow run builders/build_betascan_models.nf --outdir models/betascan/
nextflow run builders/build_impute_models.nf --outdir models/imputation/
```
> **Note:**  the builder scripts may need revision so as not to exceed available computational resources, particularly HM450 (`build_models.nf`), which requires ~30 GB of GPU memory and ~5-6.5 h per latent dim. By default, each builder trains one model at a time. This can be changed with `--max_forks <n>` (or `MAX_FORKS=<n>` with `run_build.sh`). Please review these settings prior to building models.

Optionally, [`run_build.sh`](run_build.sh) submits all six builders, plus the [embedding jobs](#cross-modality-matrix-embeddings) below, as SLURM jobs. As configured, the long builds (impute, gene split, betascan) share one GPU, the small RNA/RPPA builds share another, and each HM450 latent dim gets its own job. Set cluster settings first (all options at the top of [scripts/slurm_common.sh](scripts/slurm_common.sh)):
```bash
export GPU_PARTITION=<gpu partition> CPU_PARTITION=<cpu partition> SLURM_ACCOUNT=<account>
export R_MODULE=<R module>    # If cluster loads R via modules; otherwise R on PATH
./run_build.sh --test
./run_build.sh
```

## Cross-Modality Matrix Embeddings
`run_build.sh` also generates the embeddings for the [cross-modality matrix experiments](#experiment-table):

| Script | Outputs | Notes |
|-|-|-|
| [generate_embeddings.py](scripts/generate_embeddings.py) `-i` | `data/tcga.<modality>.isect.<dim>.embeddings.tsv` | One per modality (rna, hm450, rppa) and dim (64-1280); encodes the RNA ∩ RPPA ∩ HM450 samples |
| [generate_bulkformer_embeddings.py](scripts/generate_bulkformer_embeddings.py) | `data/tcga.rna_tumor.bulkformer<scale>.embeddings.tsv` | One per scale (37M, 50M, 93M, 127M, 147M); encodes `data/tcga.tumor.hugo.tsv` |
| [train_gigapath_attention_mil.py](scripts/train_gigapath_attention_mil.py) | `data/gigapath_attn/seed<seed>_fold<fold>.embeddings.tsv` | One per fold (0, 1, 2); attention pooling over tile bags. Only with `FETCH_GIGAPATH=1` |

---
# Experiment Table

All experiments beyond the initial setup and model building, above, can be completed via [run_experiments.sh](run_experiments.sh). Note that running individual scripts from the table below with unique configurations may alter seed consumption and produce different results than those reported. Many scripts listed below possess default arguments that differ from the reported configurations. See run_experiments.sh or refer to the preprint for the exact arguments used.

[run_experiments.sh](run_experiments.sh) submits each step as a SLURM job, with figures gated on respective data production. Set cluster settings first (all options at the top of [scripts/slurm_common.sh](scripts/slurm_common.sh)):
```bash
export GPU_PARTITION=<gpu partition> CPU_PARTITION=<cpu partition> SLURM_ACCOUNT=<account>
export R_MODULE=<R module>    # If cluster loads R via modules; otherwise R on PATH
./run_experiments.sh --test   # test
./run_experiments.sh
```

| Exp Name                       |Analysis Script(s)|Figure(s)/ Stats|
|----------------------------|-|-|
| gene_split_rotate_betascan |[gene_split_betascan.py](scripts/gene_split_betascan.py)|[gene_split_by_beta.py](figures/gene_split_by_beta.py)|
| gene_split_rotate_impute   |[gene_split_impute.py](scripts/gene_split_impute.py)|**N/A**|
| tcga_seed_rotate           |[tcga_seed_rotate.py](scripts/tcga_seed_rotate.py)|**N/A**|
| gene_split_rotate_curve    |[gene_split_curve.py](scripts/gene_split_curve.py)|[rotation_by_anchor.py](figures/rotation_by_anchor.py)|
| gene_split_rotate          |[gene_split_transform.py](scripts/gene_split_transform.py)|[gene_split_by_dim.py](figures/gene_split_by_dim.py), [gene_split_by_cancer.py](figures/gene_split_by_cancer.py), [gene_split_reconstruction_by_gene.py](figures/gene_split_reconstruction_by_gene.py)|
| tcga_to_meta_rotate_curve  |[cross_cohort_curve.py](scripts/cross_cohort_curve.py)|[rotation_by_anchor.py](figures/rotation_by_anchor.py)|
| tcga_to_meta_linear        |[cross_cohort_transform_linear.py](scripts/cross_cohort_transform_linear.py)|**N/A**|
| tcga_to_meta_mbatch        |[tcga_meta_mbatch.sh](scripts/tcga_meta_mbatch.sh), [tcga_to_meta_mbatch.py](scripts/tcga_to_meta_mbatch.py), [mbatch_ebnplus.R](scripts/mbatch_ebnplus.R)|**N/A**|
| tcga_to_meta_rotate        |[cross_cohort_transform.py](scripts/cross_cohort_transform.py)|[cross_cohort_umap.py](figures/cross_cohort_umap.py), [cross_cohort_sankey.py](figures/cross_cohort_sankey.py)|
| rna_to_rppa_rotate         |     |     |
| meth_to_rna_rotate         |     |     |
| meth_to_rppa_rotate        |     |     |
| rna_to_rppa_rotate_curve   |[cross_modality_curve.py](scripts/cross_modality_curve.py)|[cross_modality_by_cancer.py](figures/cross_modality_by_cancer.py), [cross_modality_ffnn_vs_rotation.py](figures/cross_modality_ffnn_vs_rotation.py)|
| rna_to_rppa_ffnn_curve     |[cross_modality_curve.py](scripts/cross_modality_curve.py)|[cross_modality_by_cancer.py](figures/cross_modality_by_cancer.py), [cross_modality_ffnn_vs_rotation.py](figures/cross_modality_ffnn_vs_rotation.py)|
| crossmod_matrix_rotate_centered |[cross_modality_matrix_transform_centered.py](scripts/cross_modality_matrix_transform_centered.py)|[cross_modality_matrix_heatmap.py](figures/cross_modality_matrix_heatmap.py), [cross_modality_matrix_heatmap_omics.py](figures/cross_modality_matrix_heatmap_omics.py), [cross_modality_matrix_heatmap_bulkformer.py](figures/cross_modality_matrix_heatmap_bulkformer.py), [cross_modality_matrix_heatmap_full.py](figures/cross_modality_matrix_heatmap_full.py), [cross_modality_matrix_heatmap_delta.py](figures/cross_modality_matrix_heatmap_delta.py), [cross_modality_matrix_gigapath.py](figures/cross_modality_matrix_gigapath.py), [cross_modality_matrix_umap.py](figures/cross_modality_matrix_umap.py)|
| crossmod_matrix_rotate_scale |[cross_modality_matrix_transform.py](scripts/cross_modality_matrix_transform.py)|**N/A**|
| crossmod_matrix_norotation |[cross_modality_matrix_transform.py](scripts/cross_modality_matrix_transform.py) `--no-rotation`|[cross_modality_matrix_rotation_gain.py](figures/cross_modality_matrix_rotation_gain.py), [cross_modality_matrix_heatmap_omics_norotation.py](figures/cross_modality_matrix_heatmap_omics_norotation.py), [cross_modality_matrix_heatmap_bulkformer_norotation.py](figures/cross_modality_matrix_heatmap_bulkformer_norotation.py)|
| crossmod_matrix_ffnn       |[cross_modality_matrix_transform.py](scripts/cross_modality_matrix_transform.py) `--ffnn anchors`|[cross_modality_matrix_by_space.py](figures/cross_modality_matrix_by_space.py)|
| crossmod_matrix_input_space |[cross_modality_matrix_raw_ffnn.py](scripts/cross_modality_matrix_raw_ffnn.py), [cross_modality_matrix_raw_rotation.py](scripts/cross_modality_matrix_raw_rotation.py)|[cross_modality_matrix_by_space.py](figures/cross_modality_matrix_by_space.py)|

The `crossmod_matrix_*` experiments cover every ordered pair of ten sources: the AE-isect omics (`rna`, `rppa`, `meth`), five BulkFormer scales (`bf37m`, `bf50m`, `bf93m`, `bf127m`, `bf147m`), and two Prov-GigaPath sources (`gigapath` mean-pooled, `gigapath_attn` attention-pooled). [cross_modality_matrix_combine.py](scripts/cross_modality_matrix_combine.py) takes these per-pair and merges the results into the one table that subsequent figures are based on. Figures select rows by condition, so the comparison figures (`rotation_gain`, both `*_norotation`, `by_space`) need `crossmod_matrix_rotate_centered` alongside the condition they difference against it.

> **Note:** Some experiments, particularly cross-modal and FFNN training, are computationally expensive. We recommend allocating approximately 65 GB of GPU memory to provide a comfortable ceiling for HM450 (methylation) FFNN training and RNA ↔ RPPA learning curves.

> **Note:** GPU nondeterminism may prevent bit-exact reproducibility across runs, even with seeds fixed elsewhere in the pipeline. If this is problematic, consider adding `torch.manual_seed(123)` and `torch.use_deterministic_algorithms(True)`.

**Reference script:** [generate_embeddings.py](scripts/generate_embeddings.py) is used by `run_build.sh` only for the [AE-isect embeddings](#cross-modality-matrix-embeddings). It encodes a dataset with a trained model and writes the embeddings (samples × latent dims) to a TSV. Run `cd scripts && ./generate_embeddings.py -h` for more information. 

---
# Running All Stages
Each stage has one script: [`run_setup.sh`](run_setup.sh) (data), [`run_build.sh`](run_build.sh) (models), [`run_experiments.sh`](run_experiments.sh) (results and figures, see [Experiment Table](#experiment-table)). Set cluster settings first (all options at the top of [scripts/slurm_common.sh](scripts/slurm_common.sh)):
```bash
export GPU_PARTITION=<gpu partition> CPU_PARTITION=<cpu partition> SLURM_ACCOUNT=<account>
export R_MODULE=<R module>    # If cluster loads R via modules; otherwise R on PATH
```
With the [Manual Prerequisites](#manual-prerequisites) in place, chain the stages so each waits for the previous one to succeed:
```bash
setup=$(./run_setup.sh)
builds=$(./run_build.sh --after "$setup")
./run_experiments.sh --after "$builds"
```
Without SLURM, activate the env and run `./run_setup.sh --local && ./run_build.sh --local && ./run_experiments.sh --local`. Jobs then run one at a time; the largest need ~30 GB (HM450 builds) to ~65 GB (cross-modality FFNN) of GPU memory. With downloaded models in place, still run `run_build.sh` for the [embedding jobs](#cross-modality-matrix-embeddings), the gene split data files, and the betascan latent mu ([generate_betascan_mu.py](scripts/generate_betascan_mu.py)), none of which are in the download; finished models are skipped.

### Flags (all stages): 
```bash
--test          # Dry run 
--local         # Run without SLURM 
--after <ids>   # Wait on job id 
--only <names>  # Run only the named jobs (as listed by `--test`)
```

# License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for more details.

# Maintainers
Current Maintainers:
- Kaden Coulter (GitHub kbcoulter)
- Pranav Kolluri (GitHub pranavkolluri)
- Kyle Ellrott (GitHub kellrott)


<h1 align="center">Embedding Rotation</h1>
<h3 align="center">Alignment of embedding spaces using linear transformation to enable multi-modal cancer data projection</h3>

# Table of Contents
- [Introduction](#introduction)
- [Install](#install)
- [Data Availability & Setup](#data-availability--setup)
- [Model Availability](#model-availability)
  - [Building Models](#building-models)
- [Experiment Table](#experiment-table)
- [License](#license)
- [Maintainers](#maintainers)

---
# Introduction
...

Visit BioRxiv for the preprint of this work (open access):

# Install
## Install Python Dependencies
The [environment.yml](environment.yml) creates the `embedding-rotation` conda/mamba env with Python 3.10 and Nextflow, then installs [Embedding Kit v.0.5.](https://github.com/embedding-kit/embedding-kit/tree/v0.5) and the pinned Python packages in [requirements.txt](requirements.txt):
```bash
mamba env create -f environment.yml   
mamba activate embedding-rotation
```
> **Note:** `torch==2.11.0` installs the default CUDA 13.0 build. If your GPU driver doesn't support CUDA 13.0, install the matching [PyTorch build](https://pytorch.org/get-started/previous-versions/) after creating the env.

## Install R Dependencies (MBatch)
Required only for the [MBatch EBN+](https://github.com/MD-Anderson-Bioinformatics/BatchEffectsPackage/tree/2024-05-29-1000) baseline ([`tcga_to_meta_mbatch.py`](scripts/tcga_to_meta_mbatch.py)). Requires R 4.4.2. Note this installs into the personal R library, not the conda/mamba env.
```
module load R/4.4.2   # HPC w/ env modules; otherwise use R 4.4.2 install
Rscript requirements.R
```

# Data Availability & Setup

All TCGA modalities (RNA, RPPA, HM450) are primary tumor samples only, one sample per patient. Though data appears to be provided via GitLFS, this is not yet available.

[`setup_data.sh`](prep/setup_data.sh) fetches and prepares all data from [GDC](https://gdc.cancer.gov/developers/gdc-application-programming-interface-api), [BMEG](https://bmeg.io), and [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric), then checks it with [`test_fetch.py`](prep/test_fetch.py) and builds the TCGA RNA ∩ RPPA ∩ HM450 sample index ([`build_tcga_isect_index.py`](scripts/build_tcga_isect_index.py)). Each step and its expected outputs are described in [prep/README.md](prep/README.md), provided as a reference if automated setup fails.

## Manual Prerequisites
Two files must be in place before running setup.

**Cancer-type labels** (`data/gdan_labels.tsv`): Download `gdan_labels.tsv` from the [CCG-TMP-2022 publication page](https://gdc.cancer.gov/about-data/publications/CCG-TMP-2022) using the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool), and save it to `data/`. The file has 2 tab-separated columns and no header: 
- A 12-character TCGA patient barcode 
- A `<TISSUE>_<subtype>` label (e.g. `TCGA-RZ-AB0B	UVM_1`). 

**BMEG credentials** (`bmeg_credentials.json`): TCGA RNA-seq is pulled from [BMEG](https://bmeg.io), which requires a credentials file available for request from the [BMEG Access Menu](https://bmeg.io/analyze/access). You'll receive a command resembling the following, which should be run from the repo root:
```bash
echo '{"OauthEmail":"myemail@gmail.com","OauthAccessToken":"some_long_code","OauthExpires":another_code} ' > bmeg_credentials.json
```

## Setup
From the repo root, with the `embedding-rotation` env active (add `--account`/`--partition` as your cluster requires):
```bash
mkdir -p logs && sbatch --output=logs/setup_data_%j.log --time=24:00:00 --mem=32G prep/setup_data.sh
```
Without Slurm, run `bash prep/setup_data.sh`. Steps whose outputs already exist are skipped, so an interrupted run can be resubmitted to resume.

# Model Availability
All constructed models are available for download at [LINK]() (In Progress). Models can also be built using their respective model_builder Nextflow script. Refer to [Building Models](#building-models) for instructions.

**Model name format**: `<Source>-[Subset]-<Modality>-<AE|VAE>-<Latent Dim>-[Seed]-[Variable]`, e.g. `TCGA-RNA-AE-512`.

| Model | Experiment | Count | Model Builder |
|-|-|-|-|
| `TCGA-RNA-AE-<dim>` | Cross-modality | 7 | [build_models_tcga_pancancer.nf](builders/build_models_tcga_pancancer.nf) |
| `TCGA-RPPA-AE-<dim>` | Cross-modality | 7 | [build_models.nf](builders/build_models.nf) |
| `TCGA-METH-AE-<dim>` | Cross-modality | 7 | [build_models.nf](builders/build_models.nf) |
| `TCGA-BRCA-RNA-AE-<dim>` | Cross-cohort | 7 | [build_models.nf](builders/build_models.nf) |
| `META-RNA-AE-<dim>` | Cross-cohort | 7 | [build_models.nf](builders/build_models.nf) |
| `TCGA-BRCA-RNA-AE-<dim>-<seed>` | Seed rotation | 35 | [build_seed_models.nf](builders/build_seed_models.nf) |
| `TCGA-SET<A\|B>-RNA-AE-<dim>-<seed>` | Gene split | 70 | [build_gene_split_models.nf](builders/build_gene_split_models.nf) |
| `TCGA-SET<A\|B>-RNA-VAE-512-<seed>-B<β>` | Betascan | 80 | [build_betascan_models.nf](builders/build_betascan_models.nf) |
| `TCGA-SET<A\|B>-RNA-AE-512-<seed>-O<pct>` | Imputation | 250 | [build_impute_models.nf](builders/build_impute_models.nf) |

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
> **Note:**  the builder scripts may need revision so as not to exceed available computational resources, particularly HM450 (`build_models.nf`), which requires ~30 GB of GPU memory and ~5-6.5 h per latent dim. By default, each builder trains one model at a time. This can be changed with `--max_forks <n>` (or `MAX_FORKS=<n>` with `build_all_models.sh`). Please review these settings prior to building models.

[`build_all_models.sh`](build_all_models.sh) combines these builders, running in turn, into a single script. However, we recommend submitting each builder as its own job. Running all six in sequence is time intensive, and models differ widely in their compute needs.

---
# Experiment Table

All experiments beyond the initial setup and model building, above, can be completed via [run_pipeline.sh](run_pipeline.sh) or via [Makefile](Makefile) (**Currently Unavailable**). Note that running individual scripts from the table below with unique configurations may alter seed consumption and produce different results than those reported. Many scripts listed below possess default arguments that differ from the reported configurations. See run_pipeline.sh or refer to the preprint for the exact arguments used.

[run_pipeline.sh](run_pipeline.sh) submits each step as a SLURM job, with figures gated on respective data production. To run, set your cluster's settings as environment variables first (listed at top of script):

```bash
export GPU_PARTITION=<gpu partition> CPU_PARTITION=<cpu partition> SLURM_ACCOUNT=<account>
export R_MODULE=<R module>   # only if your cluster loads R via environment modules; otherwise R must be on PATH
./run_pipeline.sh --test # test
./run_pipeline.sh
```

| Exp Name                       |Analysis Script(s)|Figure(s)/ Stats|
|----------------------------|-|-|
| gene_split_rotate_betascan |[gene_split_betascan.py](scripts/gene_split_betascan.py)|[fig_betascan.py](figures/fig_betascan.py)|
| gene_split_rotate_impute   |[gene_split_impute.py](scripts/gene_split_impute.py)|**N/A**|
| tcga_seed_rotate           |[tcga_seed_rotate.py](scripts/tcga_seed_rotate.py)|**N/A**|
| gene_split_rotate_curve    |[gene_split_curve.py](scripts/gene_split_curve.py)|[fig22_accuracy_by_anchor.py](figures/fig22_accuracy_by_anchor.py)|
| gene_split_rotate          |[gene_split_transform.py](scripts/gene_split_transform.py)|[fig21_rmsd_recognition_by_dim.py](figures/fig21_rmsd_recognition_by_dim.py), [fig23_rmsd_recognition_by_cancer.py](figures/fig23_rmsd_recognition_by_cancer.py), [fig24_reconstruction_performance.py](figures/fig24_reconstruction_performance.py)|
| tcga_to_meta_rotate_curve  |[cross_cohort_curve.py](scripts/cross_cohort_curve.py)|[fig22_accuracy_by_anchor.py](figures/fig22_accuracy_by_anchor.py)|
| tcga_to_meta_linear        |[cross_cohort_transform_linear.py](scripts/cross_cohort_transform_linear.py)|**N/A**|
| tcga_to_meta_mbatch        |[tcga_meta_mbatch.sh](scripts/tcga_meta_mbatch.sh), [tcga_to_meta_mbatch.py](scripts/tcga_to_meta_mbatch.py), [mbatch_ebnplus.R](scripts/mbatch_ebnplus.R)|**N/A**|
| tcga_to_meta_rotate        |[cross_cohort_transform.py](scripts/cross_cohort_transform.py)|[fig32_umap_alignment.py](figures/fig32_umap_alignment.py), [fig33_transform_prediction_sankey.py](figures/fig33_transform_prediction_sankey.py)|
| rna_to_rppa_rotate         |     |     |
| meth_to_rna_rotate         |     |     |
| meth_to_rppa_rotate        |     |     |
| rna_to_rppa_rotate_curve   |[cross_modality_curve.py](scripts/cross_modality_curve.py)|[fig41_f1_recognition_by_cancer.py](figures/fig41_f1_recognition_by_cancer.py), [fig42_ffnn_comparison.py](figures/fig42_ffnn_comparison.py)|
| rna_to_rppa_ffnn_curve     |[cross_modality_curve.py](scripts/cross_modality_curve.py)|[fig41_f1_recognition_by_cancer.py](figures/fig41_f1_recognition_by_cancer.py), [fig42_ffnn_comparison.py](figures/fig42_ffnn_comparison.py)|


> **Note:** Some experiments, particularly cross-modal and FFNN training, are computationally expensive. We recommend allocating approximately 65 GB of GPU memory to provide a comfortable ceiling for HM450 (methylation) FFNN training and RNA ↔ RPPA learning curves.

> **Note:** GPU nondeterminism may prevent bit-exact reproducibility across runs, even with seeds fixed elsewhere in the pipeline. If this is problematic, consider adding `torch.manual_seed(123)` and `torch.use_deterministic_algorithms(True)`.

> **Note:** Figure script names (e.g., `fig21_...`) use working figure numbers, which may not match the text. Once figures and stats are finalized, these scripts and the table above will be renamed to match the final figure numbering and/or outputs.

**Reference script:** [generate_embeddings.py](scripts/generate_embeddings.py) is not part of any experiment above. It encodes a dataset with a trained model and writes the embeddings (samples × latent dims) to a TSV. Run `cd scripts && ./generate_embeddings.py -h` for more information. 

# License
...

# Maintainers
Current Maintainers:
- Kaden Coulter (GitHub kbcoulter)
- Pranav Kolluri (GitHub pranavkolluri)
- Kyle Ellrott (GitHub kellrott)
# R dependencies (MBatch EBN+ baseline for scripts/tcga_to_meta_mbatch.py). Not part of the conda env.
# Installs into the personal library of the R used to run it, so use the same R the jobs load:
#   module load R/4.4.2 && Rscript requirements.R
# Only MBatch's required imports are installed (NGCHM/Seurat from MBatch's README are for MBatchUtils / optional).

options(Ncpus = 2)
repos <- "https://cloud.r-project.org"

install.packages(c("reticulate", "Cairo", "squash", "uwot", "remotes", "BiocManager"), repos = repos)
BiocManager::install("Biobase", update = FALSE)
install.packages(c("oompaBase", "ClassDiscovery", "PreProcess"), repos = c(repos, "http://silicovore.com/OOMPA/"))
remotes::install_github("jlmelville/vizier", upgrade = "never")

# MBatch v2.1.0, pinned to the BatchEffectsPackage master commit used for the paper
remotes::install_github("MD-Anderson-Bioinformatics/BatchEffectsPackage/apps/MBatch@93cddd2ba18ed8781b9865ba0259fafa057bcc17", upgrade = "never")

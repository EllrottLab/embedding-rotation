#!/usr/bin/env Rscript

# Standard MBatch EBN+: Corrects the source cohort onto a target cohort, trained on one set of pseudo-replicate anchor pairs. Called by tcga_to_meta_mbatch.py.
# Usage: Rscript mbatch_ebnplus.R <workdir> <run_id>

suppressPackageStartupMessages(library(MBatch))

args <- commandArgs(trailingOnly=TRUE)
workdir <- args[1]
runid <- args[2]

genes <- readLines(file.path(workdir, "genes.txt"))

read_matrix <- function(prefix)
{
  samples <- readLines(file.path(workdir, paste0(prefix, "_samples.txt")))
  values <- readBin(file.path(workdir, paste0(prefix, ".bin")), what="double", n=length(genes) * length(samples), size=8)
  matrix(values, nrow=length(genes), dimnames=list(genes, samples))
}

targetMatrix <- read_matrix("target")
sourceMatrix <- read_matrix("source")
targetAnchors <- readLines(file.path(workdir, paste0(runid, "_target_anchors.txt")))
sourceAnchors <- readLines(file.path(workdir, paste0(runid, "_source_anchors.txt")))

result <- EBNPlus_TrainAndValidateFromVector_Structures(theDataMatrix1=targetMatrix,
                                                        theDataMatrix2=sourceMatrix,
                                                        theBatchId1="TARGET",
                                                        theBatchId2="SOURCE",
                                                        theEBNP_PsuedoReplicates1Train=targetAnchors,
                                                        theEBNP_PsuedoReplicates2Train=sourceAnchors,
                                                        theEBNP_PsuedoReplicates1Validation=NULL,
                                                        theEBNP_PsuedoReplicates2Validation=NULL,
                                                        theEBNP_BatchWithZero="1",
                                                        theEBNP_FixDataSet=1, # Keep fixed
                                                        theEBNP_CorrectForZero=FALSE, # MinMax have a 0 at min, not a left-censored detection floor (theEBNP_BatchWithZero unused).
                                                        theEBNP_ParametricPriorsFlag=TRUE)

corrected <- result[["CorrectedResults"]]
corrected <- corrected[genes, paste(colnames(sourceMatrix), "SOURCE", sep=".")]
writeBin(as.vector(corrected), file.path(workdir, paste0(runid, "_corrected.bin")), size=8)

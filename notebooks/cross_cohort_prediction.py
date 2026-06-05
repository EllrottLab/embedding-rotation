#!/usr/bin/env python

from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale
import sys 
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import notebooks.common as common
import torch
import pandas as pd
import numpy as np
import embkit.models.vae.vae
import json
import argparse


def get_args():
    parser = argparse.ArgumentParser(description="Anchor based alignment experiment for Metabric. Iterates through dim, anchors, classifiers, repeats. -h for help.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, default="meta>tcga", help="Cross cohort transformation (tcga>meta, meta>tcga, or both)")
    return parser.parse_args()


def generate_predictions(direction,
                          device,
                          dtype,
                          dim,
                          models_dir,
                          num_anchors=400):
    if device is None:
        device = get_device()
    if dtype is None:
        dtype = torch.float32

    tcgaDF = common.load_tcga_brca_rna()
    mbDF = common.load_metabric_rna()

    alignTCGA, alignMB, _ = matrix_spearman_alignment_linear(tcgaDF, mbDF)
    alignTCGA = pd.Index(alignTCGA)
    alignMB = pd.Index(alignMB)

    tcgaSubtypes = common.load_tcga_brca_subtypes()
    mbSubtypes = common.load_metabric_subtypes()
    mbSamples = mbDF.index.intersection(mbSubtypes.index)
    tcgaSamples = tcgaDF.index.intersection(tcgaSubtypes.index)

    tcgaModel = factory.load(f"{models_dir}/tcga.rna_tumor.{dim}.model", device=device, dtype=dtype).eval()
    tcgaModel._sampling = False
    mbModel = factory.load(f"{models_dir}/metabric.rna_tumor.{dim}.model", device=device, dtype=dtype).eval()
    mbModel._sampling = False

    with torch.no_grad():
        tcgaTensor = dataframe_tensor(tcgaDF, device=device, dtype=dtype)
        mbTensor = dataframe_tensor(mbDF, device=device, dtype=dtype)
        tcgaEncoded = tensor_dataframe(tcgaModel.encoder(tcgaTensor)[2], index=tcgaDF.index)
        mbEncoded = tensor_dataframe(mbModel.encoder(mbTensor)[2], index=mbDF.index)

    if direction == "meta>tcga":# Easier to rea and compare 
        sourceDF, targetDF = mbDF, tcgaDF
        sourceEncoded, targetEncoded = mbEncoded, tcgaEncoded
        sourceModel, targetModel = mbModel, tcgaModel
        alignSource, alignTarget = alignMB, alignTCGA
        sourceSubtypes, sourceSamples = mbSubtypes, mbSamples
        targetSubtypes, targetSamples = tcgaSubtypes, tcgaSamples
    else:  # tcga>meta
        sourceDF, targetDF = tcgaDF, mbDF
        sourceEncoded, targetEncoded = tcgaEncoded, mbEncoded
        sourceModel, targetModel = tcgaModel, mbModel
        alignSource, alignTarget = alignTCGA, alignMB
        sourceSubtypes, sourceSamples = tcgaSubtypes, tcgaSamples
        targetSubtypes, targetSamples = mbSubtypes, mbSamples

    xTrain, _, yTrain, _ = train_test_split(
        targetDF.loc[targetSamples], targetSubtypes[targetSamples],
        test_size=0.2, random_state=123)
    clf = RandomForestClassifier(random_state=123)
    clf.fit(xTrain, yTrain)

    xEmbTrain, _, yEmbTrain, _ = train_test_split(
        targetEncoded.loc[targetSamples], targetSubtypes[targetSamples],
        test_size=0.2, random_state=123)
    clfEmb = RandomForestClassifier(random_state=123)
    clfEmb.fit(xEmbTrain, yEmbTrain)

    #(matches fig32 procrustes argument order for meta>tcgaa, should be identical)
    np.random.seed(123)
    c = np.random.choice(len(alignSource), num_anchors, replace=False)
    R, k = procrustes_scale(sourceEncoded.loc[alignSource[c]], targetEncoded.loc[alignTarget[c]])

    with torch.no_grad():
        sourceRotated = (sourceEncoded.dot(R)) * k  # Rotated into target latent space
        sourceRotatedTensor = dataframe_tensor(sourceRotated, device=device, dtype=dtype)
        sourceDecoded = tensor_dataframe(
            targetModel.decoder(sourceRotatedTensor),
            index=sourceDF.index, columns=targetDF.columns)

    xTestDecoded = sourceDecoded.loc[sourceSamples]
    xTestEmbedded = sourceRotated.loc[sourceSamples]

    pred_df = pd.DataFrame({"True": sourceSubtypes[sourceSamples]})
    pred_df["Embedded"] = clfEmb.predict(xTestEmbedded)
    pred_df["Decoded"] = clf.predict(xTestDecoded)

    return pred_df

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32

    transformation = args.transformation
    if transformation not in ["tcga>meta", "meta>tcga", "both"]:
        raise ValueError(f"{transformation} is unknown. Please select tcga>meta, meta>tcga, or both.")

    kwargs = dict(
        dim=args.dim,
        device=device,
        dtype=dtype,
        models_dir=args.models_dir)

    if transformation == "both":
        for direction in ["tcga>meta", "meta>tcga"]:
            generate_predictions(direction, **kwargs)
    else:
        generate_predictions(transformation, **kwargs)

if __name__ == "__main__":
    __main__()

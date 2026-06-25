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
    parser.add_argument("-t", "--transformation", type=str, default="meth>rppa", choices = ["meth>rppa", "rppa>meth", "both"] ,help="Cross cohort transformation (meth>rppa, rppa>meth, or both)")
    parser.add_argument("-o", "--outfile", type=str, default="../results/transformation_cross_modality_prediction.csv", help="Path to CSV file to write output to with 'transformation' to be replaced with transformation direction.")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()

def load_modality_data(): #for cross_modality UMAPS
    '''Loads and preps data for cross modality transfer.'''
    tcgaTypes = common.load_tcga_types()

    rna = common.load_tcga_rna()
    isect = tcgaTypes.index.intersection(rna.index)
    tcgaTypes = tcgaTypes[isect]

    meth = common.load_tcga_meth()
    isect = tcgaTypes.index.intersection(meth.index)
    tcgaTypes = tcgaTypes[isect]

    rppa = common.load_tcga_rppa()
    isect = tcgaTypes.index.intersection(rppa.index)
    tcgaTypes = tcgaTypes[isect]

    tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
    tissues = tissueMap.unique()
    rna = rna.loc[isect]
    meth = meth.loc[isect]
    rppa = rppa.loc[isect]

    return (rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap)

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

    rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap = load_modality_data()

    for name, d in [("rna", rna), ("meth", meth), ("rppa", rppa)]:
        if len(d) == 0:
            raise ValueError(f"Loading Failed: {name} has no common entries with other datasets.") # Should be Shared, Sanity Check
    
    target_model_name = "tcga.hm450_tumor" if direction == "rppa>meth" else "tcga.rppa_tumor"

    with torch.no_grad():
        rna_model = factory.load(f"{models_dir}/tcga.rna_tumor.{dim}.model", device=device, dtype=dtype)
        rna_model.eval()
        rna_embedded = tensor_dataframe(rna_model.encode(dataframe_tensor(rna)), index=rna.index)
        del rna_model
        torch.cuda.empty_cache() # Cleanup Mem

        meth_model = factory.load(f"{models_dir}/tcga.hm450_tumor.{dim}.model", device=device, dtype=dtype)
        meth_model.eval()
        meth_embedded = tensor_dataframe(meth_model.encode(dataframe_tensor(meth)), index=meth.index)
        if target_model_name != "tcga.hm450_tumor":
            del meth_model
            torch.cuda.empty_cache()

        rppa_model = factory.load(f"{models_dir}/tcga.rppa_tumor.{dim}.model", device=device, dtype=dtype)
        rppa_model.eval()
        rppa_embedded = tensor_dataframe(rppa_model.encode(dataframe_tensor(rppa)), index=rppa.index)
        if target_model_name != "tcga.rppa_tumor":
            del rppa_model
            torch.cuda.empty_cache()

    if direction == "rppa>meth":
        targetModel = meth_model
        sourceDF = rppa
        sourceEmbDF = rppa_embedded
        targetDF = meth
        targetDF_emb = meth_embedded
    else:
        targetModel = rppa_model
        sourceDF = meth
        sourceEmbDF = meth_embedded
        targetDF = rppa
        targetDF_emb = rppa_embedded

    np.random.seed(123)
    c = np.random.choice(len(isect), num_anchors, replace=False)
    R_to_rna, k_to_rna = procrustes_scale(sourceEmbDF.loc[isect[c]], rna_embedded.loc[isect[c]])
    R_from_rna, k_from_rna = procrustes_scale(rna_embedded.loc[isect[c]], targetDF_emb.loc[isect[c]])

    with torch.no_grad():
        rna = (sourceEmbDF.dot(R_to_rna)) * k_to_rna  # Rotated into target latent space
        rnaRotated = (rna.dot(R_from_rna)) * k_from_rna
        rnaRotatedTensor = dataframe_tensor(rnaRotated, device=device, dtype=dtype)
        sourceDecoded = tensor_dataframe(
            targetModel.decoder(rnaRotatedTensor),
            index=sourceDF.index, columns=targetDF.columns)

    xTestTransform = sourceDecoded.loc[isect]
    xTestRNA = rna.loc[isect]

    pred_df = pd.DataFrame({"True": tcgaTypes[isect]})
    pred_df["Source"] = ""
    pred_df["Embedded"] = ""
    pred_df["Decoded"] = ""

    tissue_bas_source = []
    tissue_bas_benchmark = []
    tissue_bas_emb = []
    tissue_bas_row2 = []

    for t in tissues:
        curSet = tissueMap[tissueMap == t].index

        tTrain, tTest = train_test_split(
            curSet, test_size=0.2, random_state=123)

        clf_source = RandomForestClassifier(random_state=123)
        clf_source.fit(sourceEmbDF.loc[tTrain], tcgaTypes[tTrain])
        tissue_bas_source.append(float(balanced_accuracy_score(
            tcgaTypes[tTest], clf_source.predict(sourceEmbDF.loc[tTest]))))
        pred_df.loc[curSet, "Source"] = clf_source.predict(sourceEmbDF.loc[curSet])

        clf = RandomForestClassifier(random_state=123)
        clf.fit(targetDF.loc[tTrain], tcgaTypes[tTrain])
        tissue_bas_benchmark.append(float(balanced_accuracy_score(
            tcgaTypes[tTest], clf.predict(targetDF.loc[tTest]))))
        pred_df.loc[curSet, "Decoded"] = clf.predict(xTestTransform.loc[curSet])

        clfrna = RandomForestClassifier(random_state=123)
        clfrna.fit(rna_embedded.loc[tTrain], tcgaTypes[tTrain])
        tissue_bas_emb.append(float(balanced_accuracy_score(
            tcgaTypes[tTest], clfrna.predict(rna_embedded.loc[tTest]))))
        pred_df.loc[curSet, "Embedded"] = clfrna.predict(xTestRNA.loc[curSet])

        tissue_bas_row2.append(float(balanced_accuracy_score(
            tcgaTypes[curSet], pred_df.loc[curSet, "Embedded"]))) #?

    benchmark_ba_source = float(np.mean(tissue_bas_source))
    benchmark_ba = float(np.mean(tissue_bas_benchmark))
    benchmark_ba_emb = float(np.mean(tissue_bas_emb))
    row2_ba = float(np.mean(tissue_bas_row2))

    stats: dict[str, object] = {
        "benchmark_ba_source": benchmark_ba_source,
        "benchmark_ba": benchmark_ba,
        "benchmark_ba_emb": benchmark_ba_emb,
        "row2_ba": row2_ba}

    embeddings = {
        "sourceRotated": xTestRNA,
        "sourceToTarget": rnaRotated.loc[isect],
        "targetEncoded": targetDF_emb.loc[isect]}

    return pred_df, None, stats, embeddings

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32

    transformation = args.transformation
    if transformation not in ["meth>rppa", "rppa>meth", "both"]:
        raise ValueError(f"{transformation} is unknown. Please select tcga>meta, meta>tcga, or both.")

    kwargs = dict(
        dim=args.dim,
        device=device,
        dtype=dtype,
        models_dir=args.models_dir)

    results = []
    if transformation == "both":
        for direction in ["meth>rppa", "rppa>meth"]:
            pred_df, _, stats, _ = generate_predictions(direction, **kwargs)
            outpath = args.outfile.replace("transformation", direction)
            pred_df.to_csv(outpath)

            stats["direction"] = transformation
            results.append(stats)
    else: # SIngle dir
        pred_df, _, stats, _ = generate_predictions(transformation, **kwargs)
        outpath = args.outfile.replace("transformation", transformation)
        pred_df.to_csv(outpath)

        stats["direction"] = transformation
        results.append(stats)

    if args.savestats:
        if not os.path.exists("../stats"):
            os.makedirs("../stats")
        stats_df = pd.DataFrame(results)
        stats_df.to_csv("../stats/cross_modality_prediction_stats.tsv", sep="\t", index=False)

if __name__ == "__main__":
    __main__()

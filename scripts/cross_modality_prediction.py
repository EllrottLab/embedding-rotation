#!/usr/bin/env python

from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import procrustes_scale_centered
import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import common
import torch
import pandas as pd
import numpy as np
import embkit.models.vae.vae
import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Anchor based alignment experiment for Metabric. Iterates through dim, anchors, classifiers, repeats. -h for help.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, default="meth_to_rppa", choices = ["meth_to_rppa", "rppa_to_meth", "both"] ,help="Cross cohort transformation (meth_to_rppa, rppa_to_meth, or both)")
    parser.add_argument("-o", "--outfile", type=str, default="../results/cross_modality/transformation_cross_modality_prediction.tsv", help="Path to TSV file to write output to with 'transformation' to be replaced with transformation direction.")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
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

    rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap = common.load_tcga_all()

    for name, d in [("rna", rna), ("meth", meth), ("rppa", rppa)]:
        if len(d) == 0:
            raise ValueError(f"Loading Failed: {name} has no common entries with other datasets.") # Should be Shared, Sanity Check
    
    target_model_name = "tcga.hm450_tumor" if direction == "rppa_to_meth" else "tcga.rppa_tumor"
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

    if direction == "rppa_to_meth":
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

    tissue_splits = {}
    held_out = pd.Index([])
    for t in tissues:
        curSet = tissueMap[tissueMap == t].index
        tTrain, tTest = train_test_split(curSet, test_size=0.2, random_state=123)
        tissue_splits[t] = (curSet, tTrain, tTest)
        held_out = held_out.union(tTest)

    np.random.seed(123)
    anchor_pool = isect.difference(held_out)
    anchor_samples = np.random.choice(anchor_pool, num_anchors, replace=False)
    R_to_rna, k_to_rna, x_to_rna, y_to_rna, _ = procrustes_scale_centered(sourceEmbDF.loc[anchor_samples], rna_embedded.loc[anchor_samples])
    #This is not problematic 2-hop. Hop fit on source data. Depreciate?
    R_from_rna, k_from_rna, x_from_rna, y_from_rna, _ = procrustes_scale_centered(rna_embedded.loc[anchor_samples], targetDF_emb.loc[anchor_samples])

    with torch.no_grad():
        rna = ((sourceEmbDF - x_to_rna).dot(R_to_rna)) * k_to_rna + y_to_rna  # Rotated into target latent space
        rnaRotated = ((rna - x_from_rna).dot(R_from_rna)) * k_from_rna + y_from_rna
        rnaRotatedTensor = dataframe_tensor(rnaRotated, device=device, dtype=dtype)
        sourceDecoded = tensor_dataframe(
            targetModel.decoder(rnaRotatedTensor),
            index=sourceDF.index, columns=targetDF.columns)

    xTestTransform = sourceDecoded.loc[isect]
    xTestRNA = rna.loc[isect]

    pred_df = pd.DataFrame({"true": tcgaTypes[isect]})
    pred_df["source"] = ""
    pred_df["nodecode"] = ""
    pred_df["decoded"] = ""

    tissue_bas_source = []
    tissue_bas_benchmark = []
    tissue_bas_emb = []

    for t in tissues:
        _, tTrain, tTest = tissue_splits[t]

        clf_source = RandomForestClassifier(random_state=123)
        clf_source.fit(sourceEmbDF.loc[tTrain], tcgaTypes[tTrain])
        source_test_preds = clf_source.predict(sourceEmbDF.loc[tTest])
        tissue_bas_source.append(float(balanced_accuracy_score(tcgaTypes[tTest], source_test_preds)))
        pred_df.loc[tTest, "source"] = source_test_preds

        clf = RandomForestClassifier(random_state=123)
        clf.fit(targetDF.loc[tTrain], tcgaTypes[tTrain])
        tissue_bas_benchmark.append(float(balanced_accuracy_score(
            tcgaTypes[tTest], clf.predict(targetDF.loc[tTest]))))
        pred_df.loc[tTest, "decoded"] = clf.predict(xTestTransform.loc[tTest])

        clfrna = RandomForestClassifier(random_state=123)
        clfrna.fit(rna_embedded.loc[tTrain], tcgaTypes[tTrain])
        tissue_bas_emb.append(float(balanced_accuracy_score(
            tcgaTypes[tTest], clfrna.predict(rna_embedded.loc[tTest]))))
        pred_df.loc[tTest, "nodecode"] = clfrna.predict(xTestRNA.loc[tTest])

    benchmark_ba_source = float(np.mean(tissue_bas_source))
    benchmark_ba = float(np.mean(tissue_bas_benchmark))
    benchmark_ba_emb = float(np.mean(tissue_bas_emb))

    stats: dict[str, object] = {
        "benchmark_ba_source": benchmark_ba_source,
        "benchmark_ba": benchmark_ba,
        "benchmark_ba_nodecode": benchmark_ba_emb}

    embeddings = {
        "sourceRotated": xTestRNA,
        "sourceToTarget": rnaRotated.loc[isect],
        "targetEncoded": targetDF_emb.loc[isect]}

    return pred_df, None, stats, embeddings

def __main__():
    args = get_args()
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    device = get_device()
    dtype = torch.float32

    transformation = args.transformation
    if transformation not in ["meth_to_rppa", "rppa_to_meth", "both"]:
        raise ValueError(f"{transformation} is unknown. Please select meth_to_rppa, rppa_to_meth, or both.")

    kwargs = dict(
        dim=args.dim,
        device=device,
        dtype=dtype,
        models_dir=args.models_dir)

    results = []
    if transformation == "both":
        for direction in ["meth_to_rppa", "rppa_to_meth"]:
            pred_df, _, stats, _ = generate_predictions(direction, **kwargs)
            outpath = args.outfile.replace("transformation", direction)
            pred_df.to_csv(outpath, sep="\t")
            print(f"Saved {outpath}")

            stats["direction"] = direction
            results.append(stats)
    else: # SIngle dir
        pred_df, _, stats, _ = generate_predictions(transformation, **kwargs)
        outpath = args.outfile.replace("transformation", transformation)
        pred_df.to_csv(outpath, sep="\t")
        print(f"Saved {outpath}")

        stats["direction"] = transformation
        results.append(stats)

    if args.savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        stats_df = pd.DataFrame(results)
        stats_df.to_csv("../benchmarking_stats/cross_modality_prediction_stats.tsv", sep="\t", index=False)
        print("Saved ../benchmarking_stats/cross_modality_prediction_stats.tsv")

if __name__ == "__main__":
    __main__()

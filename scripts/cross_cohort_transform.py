#!/usr/bin/env python

from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale_centered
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
    parser.add_argument("-t", "--transformation", type=str, choices=["tcga_to_meta", "meta_to_tcga", "both"], default="meta_to_tcga", help="Cross cohort transformation (tcga_to_meta, meta_to_tcga, or both)")
    parser.add_argument("-o", "--outfile", type=str, default="../results/cross_cohort/transformation_cross_cohort_prediction.tsv", help="Path to TSV file to write output to with 'transformation' to be replaced with transformation direction.")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    parser.add_argument("--pancancer", action="store_true", help="Use pan-cancer TCGA model (tcga.rna_tumor) instead of BRCA-only (tcga.brca.rna_tumor, default).")
    return parser.parse_args()


def load_cohort_data(dim, models_dir, device=None, dtype=None, brca=True):
    """Load all direction-independent cohort data, models, and embeddings.
    Returns a dict containing encoded embeddings, subtypes, sample indices,
    alignment indices, and models for both TCGA and Metabric.
    """
    if device is None:
        device = get_device()
    if dtype is None:
        dtype = torch.float32

    if brca:
        tcga_model_prefix = "tcga.brca.rna_tumor"
        tcgaDF = common.load_tcga_brca_rna()
    else:
        tcga_model_prefix = "tcga.rna_tumor"
        tcgaDF = common.load_tcga_rna()
    mbDF = common.load_metabric_rna()

    alignTCGA, alignMB, _ = matrix_spearman_alignment_linear(tcgaDF, mbDF)
    alignTCGA = pd.Index(alignTCGA)
    alignMB = pd.Index(alignMB)

    tcgaSubtypes = common.load_tcga_brca_subtypes()
    mbSubtypes = common.load_metabric_subtypes()
    mbSamples = mbDF.index.intersection(mbSubtypes.index)
    tcgaSamples = tcgaDF.index.intersection(tcgaSubtypes.index)

    tcgaModel = factory.load(f"{models_dir}/{tcga_model_prefix}.{dim}.model", device=device, dtype=dtype).eval()
    tcgaModel._sampling = False
    mbModel = factory.load(f"{models_dir}/metabric.rna_tumor.{dim}.model", device=device, dtype=dtype).eval()
    mbModel._sampling = False

    with torch.no_grad():
        tcgaTensor = dataframe_tensor(tcgaDF, device=device, dtype=dtype)
        mbTensor = dataframe_tensor(mbDF, device=device, dtype=dtype)
        tcgaEncoded = tensor_dataframe(tcgaModel.encoder(tcgaTensor)[2], index=tcgaDF.index)
        mbEncoded = tensor_dataframe(mbModel.encoder(mbTensor)[2], index=mbDF.index)

    return {
        "tcgaDF": tcgaDF, 
        "mbDF": mbDF,
        "tcgaEncoded": tcgaEncoded, 
        "mbEncoded": mbEncoded,
        "tcgaSubtypes": tcgaSubtypes, 
        "mbSubtypes": mbSubtypes,
        "tcgaSamples": tcgaSamples, 
        "mbSamples": mbSamples,
        "alignTCGA": alignTCGA, 
        "alignMB": alignMB,
        "tcgaModel": tcgaModel, 
        "mbModel": mbModel,
        "device": device, 
        "dtype": dtype,
    }


def generate_predictions(direction, data, num_anchors=400):
    """Generate cross-cohort subtype predictions for a given rotation direction.
    Returns (pred_df, target_pred_df, stats, embeddings):
      - pred_df: source samples, columns [true, nodecode, decoded]
          true = source true labels; nodecode = clfEmb(sourceRotated); decoded = clf(sourceDecoded)
      - target_pred_df: target samples, columns [true, rotated]
          true = target true labels; rotated = clfSourceEmb(targetRotated) (target rotated into source, score by native source embedding cls)
      - stats: benchmark_ba, benchmark_ba_nodecode, n_source, n_target,
               source_counts, target_counts, nodecode_ba, decoded_ba, target_rotated_ba
      - embeddings: {"sourceRotated": ..., "targetEncoded": ...}
    """
    device = data["device"]
    dtype = data["dtype"]

    if direction == "meta_to_tcga":
        sourceDF = data["mbDF"]
        targetDF = data["tcgaDF"]
        sourceEncoded = data["mbEncoded"]
        targetEncoded = data["tcgaEncoded"]
        sourceModel = data["mbModel"]
        targetModel = data["tcgaModel"]
        sourceAlign = data["alignMB"]
        targetAlign = data["alignTCGA"]
        sourceSubtypes = data["mbSubtypes"]
        sourceSamples = data["mbSamples"]
        targetSubtypes = data["tcgaSubtypes"]
        targetSamples = data["tcgaSamples"]
    else:  # tcga_to_meta
        sourceDF = data["tcgaDF"]
        targetDF = data["mbDF"]
        sourceEncoded = data["tcgaEncoded"]
        targetEncoded = data["mbEncoded"]
        sourceModel = data["tcgaModel"]
        targetModel = data["mbModel"]
        sourceAlign = data["alignTCGA"]
        targetAlign = data["alignMB"]
        sourceSubtypes = data["tcgaSubtypes"]
        sourceSamples = data["tcgaSamples"]
        targetSubtypes = data["mbSubtypes"]
        targetSamples = data["mbSamples"]

    xTrain, xTest, yTrain, yTest = train_test_split(
        targetDF.loc[targetSamples], targetSubtypes[targetSamples],
        test_size=0.2, random_state=123)
    clf = RandomForestClassifier(random_state=123)
    clf.fit(xTrain, yTrain)
    benchmark_ba = float(balanced_accuracy_score(yTest, clf.predict(xTest)))

    xEmbTrain, xEmbTest, yEmbTrain, yEmbTest = train_test_split(
        targetEncoded.loc[targetSamples], targetSubtypes[targetSamples],
        test_size=0.2, random_state=123)
    clfEmbBenchmark = RandomForestClassifier(random_state=123)
    clfEmbBenchmark.fit(xEmbTrain, yEmbTrain)
    benchmark_ba_nodecode = float(balanced_accuracy_score(yEmbTest, clfEmbBenchmark.predict(xEmbTest)))

    clfEmb = RandomForestClassifier(random_state=123)
    clfEmb.fit(targetEncoded.loc[targetSamples], targetSubtypes[targetSamples])

    # Dep This, Unused Everywhere Now
    clfSourceEmb = RandomForestClassifier(random_state=123)
    clfSourceEmb.fit(sourceEncoded.loc[sourceSamples], sourceSubtypes[sourceSamples])

    np.random.seed(123)
    c = np.random.choice(len(sourceAlign), num_anchors, replace=False)
    R, k, x, y, _ = procrustes_scale_centered(sourceEncoded.loc[sourceAlign[c]], targetEncoded.loc[targetAlign[c]])
    R2, k2, x2, y2, _ = procrustes_scale_centered(targetEncoded.loc[targetAlign[c]], sourceEncoded.loc[sourceAlign[c]])

    with torch.no_grad():
        sourceRotated = ((sourceEncoded - x).dot(R)) * k + y
        sourceRotatedTensor = dataframe_tensor(sourceRotated, device=device, dtype=dtype)
        sourceDecoded = tensor_dataframe(
            targetModel.decoder(sourceRotatedTensor),
            index=sourceDF.index, columns=targetDF.columns)

    targetRotated = ((targetEncoded - x2).dot(R2)) * k2 + y2

    xTestDecoded = sourceDecoded.loc[sourceSamples]
    xTestEmbedded = sourceRotated.loc[sourceSamples]

    pred_df = pd.DataFrame({"true": sourceSubtypes[sourceSamples]})
    pred_df["nodecode"] = clfEmb.predict(xTestEmbedded)
    pred_df["decoded"] = clf.predict(xTestDecoded)
    nodecode_ba = float(balanced_accuracy_score(pred_df["true"], pred_df["nodecode"]))
    decoded_ba = float(balanced_accuracy_score(pred_df["true"], pred_df["decoded"]))

    targetRotPred = clfSourceEmb.predict(targetRotated.loc[targetSamples])
    target_pred_df = pd.DataFrame({
        "true": targetSubtypes[targetSamples],
        "rotated": targetRotPred,
    })
    target_rotated_ba = float(balanced_accuracy_score(target_pred_df["true"], target_pred_df["rotated"]))

    stats = {
        "benchmark_ba": benchmark_ba,
        "benchmark_ba_nodecode": benchmark_ba_nodecode,
        "n_source": len(sourceSamples),
        "n_target": len(targetSamples),
        "source_counts": sourceSubtypes[sourceSamples].value_counts().to_dict(),
        "target_counts": targetSubtypes[targetSamples].value_counts().to_dict(),
        "nodecode_ba": nodecode_ba,
        "decoded_ba": decoded_ba,
        "target_rotated_ba": target_rotated_ba}

    embeddings = {
        "sourceRotated": sourceRotated.loc[sourceSamples],
        "targetEncoded": targetEncoded.loc[targetSamples]}

    return pred_df, target_pred_df, stats, embeddings


def main():
    args = get_args()
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    device = get_device()
    dtype = torch.float32
    transformation = args.transformation

    data = load_cohort_data(dim=args.dim, models_dir=args.models_dir, device=device, dtype=dtype, brca=not args.pancancer)
    results = []
    directions = ["tcga_to_meta", "meta_to_tcga"] if transformation == "both" else [transformation]
    for direction in directions:
        pred_df, target_pred_df, stats, embeddings = generate_predictions(direction, data)
        outpath = args.outfile.replace("transformation", direction)
        pred_df.to_csv(outpath, sep="\t")
        print(f"Saved {outpath}")
        target_outpath = outpath.replace(".tsv", "_target.tsv")
        target_pred_df.to_csv(target_outpath, sep="\t")
        print(f"Saved {target_outpath}")
        stats["direction"] = direction
        results.append(stats)

    if args.savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        stats_df = pd.DataFrame(results)
        stats_df.to_csv("../results/reported_stats/cross_cohort_prediction_stats.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/cross_cohort_prediction_stats.tsv")

if __name__ == "__main__":
    main()

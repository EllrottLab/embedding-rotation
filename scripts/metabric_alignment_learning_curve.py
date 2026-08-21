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
import common
import torch
import pandas as pd
import numpy as np
import embkit.models.vae.vae
import json
import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Anchor based alignment experiment for Metabric. Iterates through dim, anchors, classifiers, repeats. -h for help.")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, default="tcga>meta", help="Cross cohort transformation (tcga>meta, meta>tcga, or both)")
    parser.add_argument("-rp", "--repeats", type=int, default=10, help="Number of repeats (anchor sampling).")
    parser.add_argument("-rg", "--experiment_range", nargs="+", type=int, default=(list(range(10, 100, 10)) + list(range(100, 1001, 100))), help="List of anchor counts to evaluate, log-scaled (Ex: 10, 20, ..., 100, 200, ..., 1000).")
    parser.add_argument("-sr", "--save_rotation", type=bool, default=False, help="Whether to save the computed rotation matrices in the output JSON (Consumes Memory - Not Reccomended).")
    parser.add_argument("-se", "--seed", type=int, default=42, help="Random seed for reproducibility of anchor sampling.")
    parser.add_argument("-o", "--outfile", type=str, default="../results/cross_cohort/transformation_alignment_learning_curve.json", help="Path to JSON file to write output to with 'transformation' to be replaced with transformation direction.")
    parser.add_argument("--pancancer", action="store_true", help="Use pan-cancer TCGA model (tcga.rna_tumor) instead of BRCA-only (tcga.brca.rna_tumor, default).")
    return parser.parse_args()

def run_anchor_experiment(direction,
                          dims,
                          device,
                          dtype,
                          tcgaDF,
                          mbDF,
                          alignTCGA,
                          alignMB,
                          mbSamples,
                          tcgaSamples,
                          tcgaSubtypes,
                          mbSubtypes,
                          tcga_model_prefix,
                          args):

    print(f"Beginning alignment calculations for transformation: {direction}")
    outpath = args.outfile.replace("transformation", direction)
    results = {}

    if direction == "tcga>meta":
        x = mbDF.loc[mbSamples]
        y = mbSubtypes[mbSamples]
    else:
        x = tcgaDF.loc[tcgaSamples]
        y = tcgaSubtypes[tcgaSamples]

    cls_array = []
    holdout_ba = []
    print("Training Classifiers with 10-fold cross-validation...")
    for fold_idx in range(10):
        xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=fold_idx)
        clf = RandomForestClassifier(random_state=fold_idx)
        clf.fit(xtrain, ytrain)
        cls_array.append(clf)
        holdout_ba.append(balanced_accuracy_score(ytest, clf.predict(xtest)))

    benchmark_ba = float(np.mean(holdout_ba))

    for dnum, dim in enumerate(dims):
        print(f"Loading Models for {dim} Latent Dims ({dnum+1}/{len(dims)})")
        tcgaModel = factory.load(f"{args.models_dir}/{tcga_model_prefix}.{dim}.model", device=device, dtype=dtype).eval()
        tcgaModel._sampling = False
        mbModel = factory.load(f"{args.models_dir}/metabric.rna_tumor.{dim}.model", device=device, dtype=dtype).eval()
        mbModel._sampling = False

        if direction == "tcga>meta":
            sourceModel = tcgaModel
            targetModel = mbModel
            sourceDF = tcgaDF
            targetDF = mbDF
            sourceAlign = alignTCGA
            targetAlign = alignMB
            sourceSubtypes = tcgaSubtypes
            sourceSamples = tcgaSamples
        else: # meta>tcga
            sourceModel = mbModel
            targetModel = tcgaModel
            sourceDF = mbDF
            targetDF = tcgaDF
            sourceAlign = alignMB
            targetAlign = alignTCGA
            sourceSubtypes = mbSubtypes
            sourceSamples = mbSamples

        rows = []
        with torch.no_grad(): # Need to polish names
            fromTensor = dataframe_tensor(sourceDF, device=device, dtype=dtype)
            toTensor = dataframe_tensor(targetDF, device=device, dtype=dtype)
            fromEncoded = tensor_dataframe(sourceModel.encoder(fromTensor)[2], index=sourceDF.index)
            toEncoded = tensor_dataframe(targetModel.encoder(toTensor)[2], index=targetDF.index)

        anchor_range = [c for c in args.experiment_range if c <= len(sourceAlign)]
        skipped_range = [c for c in args.experiment_range if c > len(sourceAlign)]
        if skipped_range:
            print(f"Skipping anchor counts exceeding the available alignment pool ({len(sourceAlign)} pairs): {skipped_range}")

        for count in tqdm(anchor_range):
            for repeat_idx in range(args.repeats):
                c = np.random.choice(len(sourceAlign), count, replace=False)
                R, k, _ = procrustes_scale(fromEncoded.loc[sourceAlign[c]], toEncoded.loc[targetAlign[c]])

                fromRotateTensor = dataframe_tensor(
                    (fromEncoded.dot(R)) * k, device=device, dtype=dtype)
                transform = tensor_dataframe(
                    targetModel.decoder(fromRotateTensor), index=sourceDF.index, columns=targetDF.columns)

                xTest = transform.loc[sourceSamples]
                yTrue = sourceSubtypes[sourceSamples]

                for clf_idx, clf in enumerate(cls_array):
                    yPred = clf.predict(xTest)
                    rows.append({
                        "dim": dim,
                        "num_anchors": count,
                        "repeat": repeat_idx,
                        "fold": clf_idx,
                        "ba": float(balanced_accuracy_score(yTrue, yPred)),
                        "rotation": R.tolist() if args.save_rotation else None})

                del fromRotateTensor, transform

        print(f"Running All-Points Ceiling for {direction}...")
        R, k, _ = procrustes_scale(fromEncoded.loc[sourceAlign], toEncoded.loc[targetAlign])
        fromRotateTensor = dataframe_tensor(
            (fromEncoded.dot(R)) * k, device=device, dtype=dtype)
        transform = tensor_dataframe(
            targetModel.decoder(fromRotateTensor), index=sourceDF.index, columns=targetDF.columns)

        rows.append({
            "dim": dim,
            "num_anchors": "all",
            "repeat": None,
            "fold": None,
            "ba": None,
            "rmsd": float(common.rmsd(transform.loc[sourceAlign].values, targetDF.loc[targetAlign].values)),
            "rotation": R.tolist() if args.save_rotation else None})
        del fromRotateTensor, transform

        print(f"Completed Dimension {dim} Saving Results...")
        results[str(dim)] = {"no-seed": rows}

        try:
            doc = {
                "description": "Metabric alignment learning curves from increasing number of anchor points (10-fold classifiers)",
                "source": "metabric_alignment_learning_curve",
                "benchmark_ba": benchmark_ba,
                "data": results}
            with open(outpath, "w") as handle:
                json.dump(doc, handle)
        except Exception as e:
            print(f"Error writing output {outpath}: {e}")

    common.calc_optimal_rmsd(data=doc)

def __main__():
    args = get_args()
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    device = get_device()
    dtype = torch.float32

    np.random.seed(args.seed)

    transformation = args.transformation
    if transformation not in ["tcga>meta", "meta>tcga", "both"]:
        raise ValueError(f"{transformation} is unknown. Please select tcga>meta, meta>tcga, or both.")

    print("Loading Data and Computing Alignment...")

    if args.pancancer:
        tcga_model_prefix = "tcga.rna_tumor"
        tcgaDF = common.load_tcga_rna()
    else:
        tcga_model_prefix = "tcga.brca.rna_tumor"
        tcgaDF = common.load_tcga_brca_rna()
    mbDF = common.load_metabric_rna()

    alignTCGA, alignMB, _ = matrix_spearman_alignment_linear(tcgaDF, mbDF)
    alignTCGA = pd.Index(alignTCGA)
    alignMB = pd.Index(alignMB)

    tcgaSubtypes = common.load_tcga_brca_subtypes()
    mbSubtypes = common.load_metabric_subtypes()
    mbSamples = mbDF.index.intersection(mbSubtypes.index) # Subsetting is redundant with brca only data, but harmless.
    tcgaSamples = tcgaDF.index.intersection(tcgaSubtypes.index)

    kwargs = dict(
        dims=args.dims, 
        device=device, 
        dtype=dtype,
        tcgaDF=tcgaDF, 
        mbDF=mbDF,
        alignTCGA=alignTCGA, 
        alignMB=alignMB,
        mbSamples=mbSamples, 
        tcgaSamples=tcgaSamples,
        tcgaSubtypes=tcgaSubtypes,
        mbSubtypes=mbSubtypes,
        tcga_model_prefix=tcga_model_prefix,
        args=args)

    if transformation == "both":
        for direction in ["tcga>meta", "meta>tcga"]:
            run_anchor_experiment(direction, **kwargs)
    else:
        run_anchor_experiment(transformation, **kwargs)

if __name__ == "__main__":
    __main__()
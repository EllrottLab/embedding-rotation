#!/usr/bin/env python

from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale_centered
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
    parser = argparse.ArgumentParser(description="Joint anchor based alignment experiment for Metabric. Runs both transformation directions together, scoring the full decoded transform and the no-decode embedded transform against matched classifiers. Iterates through dim, anchors, classifiers, repeats. -h for help.")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models", help="Path to models/data directory")
    parser.add_argument("-rp", "--repeats", type=int, default=10, help="Number of repeats (anchor sampling).")
    parser.add_argument("-rg", "--experiment_range", nargs="+", type=int, default=(list(range(10, 100, 10)) + list(range(100, 1001, 100))), help="List of anchor counts to evaluate, log-scaled (Ex: 10, 20, ..., 100, 200, ..., 1000).")
    parser.add_argument("-se", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Seeds to evaluate, seeding anchor sampling and classifiers (Ex: 123 456).")
    parser.add_argument("-o", "--outfile", type=str, default="../results/cross_cohort/transformation_alignment_learning_curve.json", help="Path to JSON file to write output to with 'transformation' to be replaced with transformation direction.")
    parser.add_argument("--pancancer", action="store_true", help="Use pan-cancer TCGA model (tcga.rna_tumor) instead of BRCA-only (tcga.brca.rna_tumor, default).")
    return parser.parse_args()

def fit_cv_classifiers(x, y, seed):
    '''Fits RandomForest classifiers on (x, y) over 10 stratified 80/20 splits. Splits are by index position (random_state=fold_idx,
    independent of seed), so raw and embedded classifiers built from the same sample set hold out the same samples per split,
    and splits are identical across seeds. Each RandomForest is seeded by seed + split index.
    Returns (cls_array, benchmark_ba).'''
    cls_array = []
    holdout_ba = []
    for fold_idx in range(10):
        xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, stratify=y, random_state=fold_idx)
        clf = RandomForestClassifier(random_state=int(seed + fold_idx))
        clf.fit(xtrain, ytrain)
        cls_array.append(clf)
        holdout_ba.append(balanced_accuracy_score(ytest, clf.predict(xtest)))
    return cls_array, float(np.mean(holdout_ba))

def run_joint_anchor_experiment(dims,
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
                                seeds,
                                args):

    outpaths = {direction: args.outfile.replace("transformation", direction) for direction in ["tcga_to_meta", "meta_to_tcga"]}
    results = {direction: {} for direction in ["tcga_to_meta", "meta_to_tcga"]}
    seed_benchmark_ba = {direction: {} for direction in ["tcga_to_meta", "meta_to_tcga"]} # {direction: {seed: raw holdout BA}}
    embedded_ceiling = {direction: {} for direction in ["tcga_to_meta", "meta_to_tcga"]} # {direction: {dim: {seed: embedded holdout BA}}}
    docs = {}

    for snum, seed in enumerate(seeds):
        np.random.seed(int(seed))

        print(f"Running seed {seed} ({snum+1}/{len(seeds)})")
        print("Training raw-expression classifiers with 10 stratified 80/20 splits...")
        tcga_cls_raw, tcga_benchmark_ba = fit_cv_classifiers(tcgaDF.loc[tcgaSamples], tcgaSubtypes[tcgaSamples], seed)
        meta_cls_raw, meta_benchmark_ba = fit_cv_classifiers(mbDF.loc[mbSamples], mbSubtypes[mbSamples], seed)
        seed_benchmark_ba["tcga_to_meta"][str(seed)] = meta_benchmark_ba # keyed by direction (target cohort)
        seed_benchmark_ba["meta_to_tcga"][str(seed)] = tcga_benchmark_ba

        for dnum, dim in enumerate(dims):
            print(f"Running dim {dim} ({dnum+1}/{len(dims)})")
            print("Loading models and encoding...")
            tcgaModel = factory.load(f"{args.models_dir}/{tcga_model_prefix}.{dim}.model", device=device, dtype=dtype).eval()
            tcgaModel._sampling = False # should be redundant now...
            mbModel = factory.load(f"{args.models_dir}/metabric.rna_tumor.{dim}.model", device=device, dtype=dtype).eval()
            mbModel._sampling = False
            with torch.no_grad():
                tcgaTensor = dataframe_tensor(tcgaDF, device=device, dtype=dtype)
                mbTensor = dataframe_tensor(mbDF, device=device, dtype=dtype)
                tcgaEncoded = tensor_dataframe(tcgaModel.encoder(tcgaTensor)[2], index=tcgaDF.index)
                mbEncoded = tensor_dataframe(mbModel.encoder(mbTensor)[2], index=mbDF.index)

            del tcgaTensor, mbTensor #cleanup

            print(f"Training embedded classifiers for {dim} latent dims...")
            tcga_cls_emb, tcga_benchmark_ba_emb = fit_cv_classifiers(tcgaEncoded.loc[tcgaSamples], tcgaSubtypes[tcgaSamples], seed)
            meta_cls_emb, meta_benchmark_ba_emb = fit_cv_classifiers(mbEncoded.loc[mbSamples], mbSubtypes[mbSamples], seed)
            for direction in ["tcga_to_meta", "meta_to_tcga"]:
                if direction == "tcga_to_meta":
                    targetModel = mbModel
                    sourceDF = tcgaDF
                    targetDF = mbDF
                    sourceAlign = alignTCGA
                    targetAlign = alignMB
                    sourceSubtypes = tcgaSubtypes
                    sourceSamples = tcgaSamples
                    fromEncoded = tcgaEncoded
                    toEncoded = mbEncoded
                    cls_raw = meta_cls_raw
                    cls_emb = meta_cls_emb
                    benchmark_ba_emb = meta_benchmark_ba_emb
                else: # meta_to_tcga
                    targetModel = tcgaModel
                    sourceDF = mbDF
                    targetDF = tcgaDF
                    sourceAlign = alignMB
                    targetAlign = alignTCGA
                    sourceSubtypes = mbSubtypes
                    sourceSamples = mbSamples
                    fromEncoded = mbEncoded
                    toEncoded = tcgaEncoded
                    cls_raw = tcga_cls_raw
                    cls_emb = tcga_cls_emb
                    benchmark_ba_emb = tcga_benchmark_ba_emb

                embedded_ceiling[direction].setdefault(str(dim), {})[str(seed)] = benchmark_ba_emb
                anchor_range = [c for c in args.experiment_range if c <= len(sourceAlign)]
                skipped_range = [c for c in args.experiment_range if c > len(sourceAlign)]

                if skipped_range: # Easier than forcing a hard error, just skip and keep going.
                    print(f"Skipping anchor counts exceeding the available alignment pool ({len(sourceAlign)} pairs): {skipped_range}")

                rows = []
                print(f"Running anchor sweep for {direction} at {dim} dims (seed {seed})...")
                for count in tqdm(anchor_range):
                    for repeat_idx in range(args.repeats):
                        c = np.random.choice(len(sourceAlign), count, replace=False)
                        R, k, x, y, _ = procrustes_scale_centered(fromEncoded.loc[sourceAlign[c]], toEncoded.loc[targetAlign[c]]) # No need for singulars
                        sourceRotated = ((fromEncoded - x).dot(R)) * k + y
                        xTestEmbedded = sourceRotated.loc[sourceSamples]
                        fromRotateTensor = dataframe_tensor(sourceRotated, device=device, dtype=dtype)
                        transform = tensor_dataframe(targetModel.decoder(fromRotateTensor), index=sourceDF.index, columns=targetDF.columns)
                        xTestDecoded = transform.loc[sourceSamples]
                        yTrue = sourceSubtypes[sourceSamples]
                        for clf_idx in range(10):
                            yPredEmbedded = cls_emb[clf_idx].predict(xTestEmbedded)
                            yPredDecoded = cls_raw[clf_idx].predict(xTestDecoded)
                            rows.append({
                                "dim": dim,
                                "seed": seed,
                                "tissue": "BRCA",
                                "num_anchors": count,
                                "repeat": repeat_idx,
                                "fold": clf_idx,
                                "ba": float(balanced_accuracy_score(yTrue, yPredDecoded)),
                                "ba_nodecode": float(balanced_accuracy_score(yTrue, yPredEmbedded))})
                        rows.append({ # Transform Error once per repeat (classifier-independent), over all Spearman-matched pairs as in the All-Points Ceiling
                            "dim": dim,
                            "seed": seed,
                            "tissue": None,
                            "num_anchors": count,
                            "repeat": repeat_idx,
                            "fold": None,
                            "ba": None,
                            "ba_nodecode": None,
                            "rmsd": float(common.rmsd(transform.loc[sourceAlign].values, targetDF.loc[targetAlign].values))})
                        del fromRotateTensor, transform

                print(f"Running all-points ceiling for {direction}...")
                R, k, x, y, _ = procrustes_scale_centered(fromEncoded.loc[sourceAlign], toEncoded.loc[targetAlign])
                fromRotateTensor = dataframe_tensor(((fromEncoded - x).dot(R)) * k + y, device=device, dtype=dtype)
                transform = tensor_dataframe(targetModel.decoder(fromRotateTensor), index=sourceDF.index, columns=targetDF.columns)
                rows.append({
                    "dim": dim,
                    "seed": seed,
                    "tissue": None,
                    "num_anchors": "all",
                    "repeat": None,
                    "fold": None,
                    "ba": None,
                    "ba_nodecode": None,
                    "rmsd": float(common.rmsd(transform.loc[sourceAlign].values, targetDF.loc[targetAlign].values))})
                del fromRotateTensor, transform # Cleanup
                results[direction].setdefault(str(dim), {})[str(seed)] = rows

                try:
                    doc = {
                        "description": "Metabric alignment learning curves from increasing number of anchor points (10 stratified 80/20 split classifiers per seed, across seeds), scoring both the full decoded transform and the no-decode embedded transform, with Transform Error recorded once per anchor repeat.",
                        "source": "metabric_alignment_learning_curve",
                        "benchmark_ba": float(np.mean(list(seed_benchmark_ba[direction].values()))),
                        "seed_benchmark_ba": seed_benchmark_ba[direction],
                        "benchmark_ba_nodecode": {dim_str: float(np.mean(list(seed_ba.values()))) for dim_str, seed_ba in embedded_ceiling[direction].items()},
                        "seed_benchmark_ba_nodecode": embedded_ceiling[direction],
                        "data": results[direction]}
                    docs[direction] = doc
                    with open(outpaths[direction], "w") as handle:
                        json.dump(doc, handle)
                    print(f"Saved {outpaths[direction]}")
                except Exception as e:
                    print(f"Error writing {outpaths[direction]}: {e}")

    for direction in ["tcga_to_meta", "meta_to_tcga"]:
        common.calc_optimal_rmsd(data=docs[direction], title=f"{direction}  all-anchor alignment, every shared sample used as an anchor")

def __main__():
    args = get_args()
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    device = get_device()
    dtype = torch.float32

    print("Loading data and computing alignment...")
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

    run_joint_anchor_experiment(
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
        seeds=args.seeds,
        args=args)

if __name__ == "__main__":
    __main__()

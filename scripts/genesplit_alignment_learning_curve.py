#!/usr/bin/env python

from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import procrustes_scale_centered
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
import warnings

def get_args():
    parser = argparse.ArgumentParser(description=" Anchor based alignment experiment for Base Genesplit. Iterates through dim, seed, anchors, classifiers, repeats. run_anchor_experiment -h for more details on the experiment function")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/genesplit", help="Path to models/data directory")
    parser.add_argument("-se", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Seeds to evaluate (Ex: 123 456).")
    parser.add_argument("-rp", "--repeats", type=int, default=10, help="Number of repeats (anchor sampling).")
    parser.add_argument("-rg", "--experiment_range", nargs="+", type=int, default=(list(range(10, 100, 10)) + list(range(100, 1001, 100))), help="List of anchor counts to evaluate, log-scaled (Ex: 10, 20, ..., 100, 200, ..., 1000).")
    parser.add_argument("-sr", "--save_rotation", type=bool, default=False, help="Whether to save the computed rotation matrices in the output JSON (Consumes Memory - Not Reccomended).")
    parser.add_argument("-o", "--outfile", type=str, default="../results/gene_split/tcga_genesplit_alignment_learning_curve.json", help="Path to JSON file to write output to.")
    return parser.parse_args()

def run_anchor_experiment(model1,
                          model2,
                          experiment_range,
                          repeats,
                          clsDict,
                          df1,
                          df2,
                          tcgaSubtypes,
                          testIndicesDict,
                          trainIndicesDict,
                          tissues,
                          device,
                          dtype,
                          seed,
                          dim,
                          save_rotation: bool = False):

    '''Run an anchor-based alignment experiment and evaluate classification performance per tissue.
    Anchors for a given fold are drawn only from that fold's own training samples (unioned across
    tissues), so the alignment used to score a fold's classifier never touches its held-out test set.'''
    print("Running Anchor Experiment...")
    rows = []

    with torch.no_grad():
        df1Tensor = dataframe_tensor(df1, device=device, dtype=dtype)
        df2Tensor = dataframe_tensor(df2, device=device, dtype=dtype)
        model1Encoded = tensor_dataframe(model1.encoder(df1Tensor)[2], index=df1.index)
        model2Encoded = tensor_dataframe(model2.encoder(df2Tensor)[2], index=df2.index)

    n_folds = len(trainIndicesDict[tissues[0]])
    train_pool_by_fold = []
    for fold_i in range(n_folds):
        pool = pd.Index([])
        for tissue in tissues:
            pool = pool.union(trainIndicesDict[tissue][fold_i])
        train_pool_by_fold.append(pool)

    test_pool_by_fold = [] # RMSD scored on each split's held-out test samples, matching BA and the FFNN learning curve
    for fold_i in range(n_folds):
        pool = pd.Index([])
        for tissue in tissues:
            pool = pool.union(testIndicesDict[tissue][fold_i])
        test_pool_by_fold.append(pool)

    warningPrinted = False
    for count in tqdm(experiment_range):
        for _ in range(repeats):
            for clfIdx in range(n_folds):
                anchor_samples = np.random.choice(train_pool_by_fold[clfIdx], count, replace=False)
                R, k, x, y, _ = procrustes_scale_centered(
                    model1Encoded.loc[anchor_samples],
                    model2Encoded.loc[anchor_samples])

                model1RotateTensor = dataframe_tensor(
                    (((model1Encoded - x).dot(R)) * k) + y,
                    device=device,
                    dtype=dtype)

                model1ToDF2 = tensor_dataframe(
                    model2.decoder(model1RotateTensor),
                    index=df1.index,
                    columns=df2.columns)

                for tissue in tissues:
                    clf = clsDict[tissue][clfIdx]
                    testIndices = testIndicesDict[tissue][clfIdx]

                    xTest = model1ToDF2.loc[testIndices]
                    yTrue = tcgaSubtypes[testIndices]

                    yPred = clf.predict(xTest)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
                        ba = float(balanced_accuracy_score(yTrue, yPred))

                        if not warningPrinted:
                            print(f"!!! Suppressed Warning: YPrediction contains class not in YTrue, likley due to fold stratification. This warning will only be printed once...")
                            warningPrinted = True

                    rows.append({
                        "dim": dim,
                        "seed": seed,
                        "tissue": tissue,
                        "num_anchors": count,
                        "fold": clfIdx,
                        "ba": ba,
                        "rotation": R.tolist() if save_rotation else None})

                rows.append({
                    "dim": dim,
                    "seed": seed,
                    "tissue": None,
                    "num_anchors": count,
                    "fold": clfIdx,
                    "ba": None,
                    "rmsd": float(common.rmsd(df2.loc[test_pool_by_fold[clfIdx]].values, model1ToDF2.loc[test_pool_by_fold[clfIdx]].values)),
                    "rotation": R.tolist() if save_rotation else None})

                del model1RotateTensor, model1ToDF2

    print("Running All-Points Ceiling (every sample as anchor)...")
    all_samples = df1.index
    R, k, x, y, _ = procrustes_scale_centered(model1Encoded.loc[all_samples], model2Encoded.loc[all_samples])
    model1RotateTensor = dataframe_tensor((((model1Encoded - x).dot(R)) * k) + y, device=device, dtype=dtype)
    model1ToDF2 = tensor_dataframe(model2.decoder(model1RotateTensor), index=df1.index, columns=df2.columns)

    rows.append({
        "dim": dim,
        "seed": seed,
        "tissue": None,
        "num_anchors": "all",
        "fold": None,
        "ba": None,
        "rmsd": float(common.rmsd(df2.loc[all_samples].values, model1ToDF2.loc[all_samples].values)),
        "rotation": R.tolist() if save_rotation else None})
    del model1RotateTensor, model1ToDF2

    print("Running Holdout Ceiling (per-fold training pool as anchors, scored on that fold's own test set)...")
    for clfIdx in range(n_folds):
        anchor_samples = train_pool_by_fold[clfIdx]
        R, k, x, y, _ = procrustes_scale_centered(
            model1Encoded.loc[anchor_samples],
            model2Encoded.loc[anchor_samples])

        model1RotateTensor = dataframe_tensor((((model1Encoded - x).dot(R)) * k) + y, device=device, dtype=dtype)
        model1ToDF2 = tensor_dataframe(model2.decoder(model1RotateTensor), index=df1.index, columns=df2.columns)

        for tissue in tissues:
            clf = clsDict[tissue][clfIdx]
            testIndices = testIndicesDict[tissue][clfIdx]

            xTest = model1ToDF2.loc[testIndices]
            yTrue = tcgaSubtypes[testIndices]

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
                ba = float(balanced_accuracy_score(yTrue, clf.predict(xTest)))

            rows.append({
                "dim": dim,
                "seed": seed,
                "tissue": tissue,
                "num_anchors": "all_holdout",
                "fold": clfIdx,
                "ba": ba,
                "rotation": R.tolist() if save_rotation else None})

        rows.append({
            "dim": dim,
            "seed": seed,
            "tissue": None,
            "num_anchors": "all_holdout",
            "fold": clfIdx,
            "ba": None,
            "rmsd": float(common.rmsd(df2.loc[test_pool_by_fold[clfIdx]].values, model1ToDF2.loc[test_pool_by_fold[clfIdx]].values)),
            "rotation": R.tolist() if save_rotation else None})
        del model1RotateTensor, model1ToDF2

    return pd.DataFrame(rows)

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    anchorDFList = {}

    outpath = args.outfile
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    seeds = args.seeds
    dims = args.dims
    tcgaTypes = common.load_tcga_types()
    seed_benchmark_ba = {}
    seed_chance_ba = {}

    for snum, seed in enumerate(seeds):
        randSeed = int(seed)
        np.random.seed(randSeed)

        print(f"Running Experiment for Seed {seed} ({snum+1}/{len(seeds)})")
        print("Loading Data and Computing Alignment...")
        df1 = common.load_expminmax_df(f"{args.models_dir}/gene_split_{seed}.set1.tsv").rename(index=lambda x: x[:12])
        df2 = common.load_expminmax_df(f"{args.models_dir}/gene_split_{seed}.set2.tsv").rename(index=lambda x: x[:12])

        # Pan-cancer tissue types
        isect = tcgaTypes.index.intersection(df1.index)
        tcgaTypes = tcgaTypes[isect]
        tissueMap = tcgaTypes.map(lambda x: x.split("_")[0])
        tissues = tissueMap.unique()

        df1Samples = df1.loc[isect]
        df2Samples = df2.loc[isect]

        print("Training Classifiers per tissue with 10 stratified 80/20 splits...")
        clsDict = {}
        testIndicesDict = {}
        trainIndicesDict = {}
        holdout_ba = []
        holdout_chance_ba = []

        for tissue in tissues:
            print(f"\tTraining classifiers for tissue: {tissue}")

            tissueMask = tissueMap == tissue
            tissueSamplesDF2 = df2Samples[tissueMask]
            tissueSubtypes = tcgaTypes[tissueMask]

            clsArrayTissue = []
            testIndicesList = []
            trainIndicesList = []

            folds = 10
            for foldIdx in range(folds):
                xTrain, xTest, yTrain, yTest = train_test_split(
                    tissueSamplesDF2,
                    tissueSubtypes,
                    test_size=0.2,
                    stratify=tissueSubtypes,
                    random_state=foldIdx) # THIS CANNOT INCLUDE THE OVERALL SEED

                clf = RandomForestClassifier(random_state=int(randSeed + foldIdx))
                clf.fit(xTrain, yTrain)
                clsArrayTissue.append(clf)
                testIndicesList.append(xTest.index)
                trainIndicesList.append(xTrain.index)
                holdout_ba.append(balanced_accuracy_score(yTest, clf.predict(xTest)))

                chance_clf = DummyClassifier(strategy="uniform", random_state=int(randSeed + foldIdx))
                chance_clf.fit(xTrain, yTrain)
                holdout_chance_ba.append(balanced_accuracy_score(yTest, chance_clf.predict(xTest)))

            clsDict[tissue] = clsArrayTissue
            testIndicesDict[tissue] = testIndicesList
            trainIndicesDict[tissue] = trainIndicesList

        seed_benchmark_ba[seed] = float(np.mean(holdout_ba))
        seed_chance_ba[seed] = float(np.mean(holdout_chance_ba))

        for dnum, dim in enumerate(dims):
            print(f"Loading Models for {dim} Latent Dims ({dnum+1}/{len(dims)})")
            model1 = factory.load(f"{args.models_dir}/gene_split_{seed}.set1.{dim}.model", device=device, dtype=dtype).eval()
            model1._sampling = False

            model2 = factory.load(f"{args.models_dir}/gene_split_{seed}.set2.{dim}.model", device=device, dtype=dtype).eval()
            model2._sampling = False

            dfLong = run_anchor_experiment(
                model1=model1,
                model2=model2,
                experiment_range=args.experiment_range,
                repeats=args.repeats,
                clsDict=clsDict,
                df1=df1,
                df2=df2,
                tcgaSubtypes=tcgaTypes,
                testIndicesDict=testIndicesDict,
                trainIndicesDict=trainIndicesDict,
                tissues=tissues,
                device=device,
                dtype=dtype,
                seed=seed,
                dim=dim,
                save_rotation=args.save_rotation)

            print(f"Completed Dimension {dim} and Seed {seed}. Saving Results...")
            anchorDFList.setdefault(str(dim), {})[str(seed)] = dfLong.to_dict(orient="records")

            try:
                docPartial = {
                    "description": "Genesplit learning curves from increasing number of alignment points (per-tissue, 10-fold)",
                    "source": "genesplit_alignment_learning_curve",
                    "benchmark_ba": max(seed_benchmark_ba.values()),
                    "seed_benchmark_ba": seed_benchmark_ba,
                    "chance_ba": float(np.mean(list(seed_chance_ba.values()))),
                    "seed_chance_ba": seed_chance_ba,
                    "data": anchorDFList}
                with open(outpath, "w") as handle:
                    json.dump(docPartial, handle)
            except Exception as e:
                print(f"Error writing checkpoint {outpath}: {e}")

    doc = {
        "description": "Genesplit learning curves from increasing number of alignment points (per-tissue, 10-fold)",
        "source": "genesplit_alignment_learning_curve",
        "benchmark_ba": max(seed_benchmark_ba.values()),
        "seed_benchmark_ba": seed_benchmark_ba,
        "chance_ba": float(np.mean(list(seed_chance_ba.values()))),
        "seed_chance_ba": seed_chance_ba,
        "data": anchorDFList}
    try:
        with open(outpath, "w") as handle:
            json.dump(doc, handle)
    except Exception as e:
        print(f"Error writing final results to {outpath}: {e}")

    common.calc_optimal_rmsd(data=doc)


if __name__ == "__main__":
    __main__()
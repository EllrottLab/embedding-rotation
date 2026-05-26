#!/usr/bin/env python

from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale
import common
import torch
import pandas as pd
import numpy as np
import embkit.models.vae.vae
import json 
import argparse 
import os
import warnings

def run_anchor_experiment(model1,
                          model2, 
                          experiment_range,
                          repeats,
                          align1,
                          align2,
                          cls_dict,
                          df1,
                          df2,
                          tcga_subtypes,
                          test_indices_dict,
                          tissues,
                          device,
                          dtype,
                          seed,
                          dim,
                          save_rotation:bool=False):
    
    '''Run an anchor-based alignment experiment and evaluate classification performance per tissue.'''
    print("Running Anchor Experiment...")
    rows = []

    with torch.no_grad():
        df1Tensor = dataframe_tensor(df1, device=device, dtype=dtype)
        df2Tensor = dataframe_tensor(df2, device=device, dtype=dtype)
        model1Encoded = tensor_dataframe(model1.encoder(df1Tensor)[2], index=df1.index)
        model2Encoded = tensor_dataframe(model2.encoder(df2Tensor)[2], index=df2.index)

    warning_printed = False
    for count in tqdm(experiment_range):
        for repnum in range(repeats):
                
                idx = np.random.choice(len(align1), count, replace=False)
        
                anchor1_ids = align1[idx]
                anchor2_ids = align2[idx]
                R, k = procrustes_scale(
                    model1Encoded.loc[anchor1_ids],#.values
                    model2Encoded.loc[anchor2_ids])

                model1_rotate_tensor = dataframe_tensor(
                    ((model1Encoded.dot(R)) * k), 
                    device=device, 
                    dtype=dtype)
                
                model1_df2_full = tensor_dataframe(
                    model2.decoder(model1_rotate_tensor), 
                    index=df1.index, 
                    columns=df2.columns)

                for tissue in tissues:
                    tissue_test_indices_list = test_indices_dict[tissue]
                    tissue_cls_array = cls_dict[tissue]
                    
                    for clf_idx, (clf, test_indices) in enumerate(zip(tissue_cls_array, tissue_test_indices_list)):
                        model1X_test = model1_df2_full.loc[test_indices] 
                        model1Y_test = tcga_subtypes[test_indices]
                        
                        preds = clf.predict(model1X_test)
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

                            ba = float(balanced_accuracy_score(model1Y_test, preds))

                            if not warning_printed:
                                print(f"!!! Suppressed Warning: YPrediction contains class not in YTrue, likley due to fold stratification. This warning will only be printed once...")
                                warning_printed = True

                        row = {
                            "dim": dim,
                            "seed": seed,
                            "tissue": tissue,
                            "num_anchors": count,
                            "fold": clf_idx,  # Which of the 10 folds
                            "ba": ba,
                            "rotation": R.tolist() if save_rotation else None}
                        rows.append(row)

                del model1_rotate_tensor # save mem
                del model1_df2_full
    
    return (pd.DataFrame(rows))

def get_args():
    parser = argparse.ArgumentParser(description=" Anchor based alignment experiment for Base Genesplit. Iterates through dim, seed, anchors, classifiers, repeats. run_anchor_experiment -h for more details on the experiment function")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/genesplit", help="Path to models/data directory")
    parser.add_argument("-r", "--rootname", type=str, default="gene_split_", help="Root part of the filename to build from (e.g. 'gene_split_').")
    parser.add_argument("-s", "--seeds", nargs="+", type=str, default=[42, 123, 456, 789, 101112], help="Seeds to evaluate (Ex: 123 456).")
    parser.add_argument("--sets", nargs="+", default=["1", "2"], help="Filename set suffixes to use when building filenames (default: set1 set2).")
    parser.add_argument("-rp", "--repeats", type=int, default=30, help="Number of repeats (anchor sampling).")
    parser.add_argument("-rg", "--experiment_range", nargs="+", type=int, default=(list(range(10, 100, 5)) + list(range(100, 950, 50))), help="List of anchor counts to evaluate (Ex: 10, 15, 20, ..., 100, 150, ..., 1000).")
    parser.add_argument("-sr", "--save_rotation", type=bool, default=False, help="Whether to save the computed rotation matrices in the output JSON (Consumes Memory - Not Reccomended).")
    parser.add_argument("-cf", "--checkpoint-file", type=str, default="../results/tcga_genesplit_alignment_learning_curve.json", help="Path to checkpoint JSON file to write progress to.")
    parser.add_argument("--resume", action="store_true", help="If set and checkpoint file exists, load it and resume from saved progress.")
    return parser.parse_args()

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    anchor_df_list = {}

    checkpoint_path = args.checkpoint_file
    if args.resume and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r") as _h:
                loaded = json.load(_h)
                anchor_df_list = loaded.get("data", {}) or {}
            print(f"Loaded checkpoint from {checkpoint_path}. Resuming...")
        except Exception as e:
            print(f"No checkpoint found at {checkpoint_path}. Continuing...")
            anchor_df_list = {}

    seeds = args.seeds
    dims = args.dims 
    tcgaTypes = common.load_tcga_types()

    for snum, seed in enumerate(seeds):
        rand_seed = int(seed)
        np.random.seed(rand_seed)

        print(f"Running Experiment for Seed {seed} ({snum+1}/{len(seeds)})")
        print("Loading Data and Computing Alignment...")
        df1 = common.load_expminmax_df(f"{args.models_dir}/{args.rootname}{seed}.set{args.sets[0]}.tsv").rename(index=lambda x: x[:12])
        df2 = common.load_expminmax_df(f"{args.models_dir}/{args.rootname}{seed}.set{args.sets[1]}.tsv").rename(index=lambda x: x[:12])
        
        shared_samples = df1.index.intersection(df2.index)
        align1 = pd.Index(shared_samples)
        align2 = pd.Index(shared_samples)

        # Pan-cancer tissue types
        isect = tcgaTypes.index.intersection(df1.index)
        tcgaTypes = tcgaTypes[isect]
        tissueMap = tcgaTypes.map(lambda x: x.split("_")[0])
        tissues = tissueMap.unique()
        
        df1_samples = df1.loc[isect]
        df2_samples = df2.loc[isect]

        print("Training Classifiers per tissue with 10-fold cross-validation...")
        
        cls_dict = {} 
        test_indices_dict = {} 
        
        for tissue in tissues:
            print(f"\tTraining classifiers for tissue: {tissue}")
            
            tissue_mask = tissueMap == tissue
            tissue_samples_df2 = df2_samples[tissue_mask]
            tissue_subtypes = tcgaTypes[tissue_mask]
            
            cls_array_tissue = []
            test_indices_list = []

            folds = 10
            for fold_idx in range(folds): # Set folds here
                xtrain, xtest, ytrain, ytest = train_test_split(
                    tissue_samples_df2, 
                    tissue_subtypes, 
                    test_size=0.2, 
                    random_state=fold_idx) # THIS CANNOT INCLUDE THE OVERALL SEED
                
                clf = RandomForestClassifier(random_state=int(rand_seed + fold_idx))
                clf.fit(xtrain, ytrain)
                cls_array_tissue.append(clf)
                test_indices_list.append(xtest.index)
            
            cls_dict[tissue] = cls_array_tissue
            test_indices_dict[tissue] = test_indices_list

        for dnum, dim in enumerate(dims): 
            print(f"Loading Models for {dim} Latent Dims ({dnum+1}/{len(dims)})")
            model1 = factory.load((f"{args.models_dir}/{args.rootname}{seed}.set{args.sets[0]}.{dim}.model"), device=device)
            model1._sampling = False
            model1.eval()

            model2 = factory.load((f"{args.models_dir}/{args.rootname}{seed}.set{args.sets[1]}.{dim}.model"), device=device).eval()
            model2._sampling = False
            model2.eval()

            df_long = run_anchor_experiment(
                model1=model1, 
                model2=model2, 
                experiment_range=args.experiment_range, 
                repeats=args.repeats,
                align1=align1,
                align2=align2,
                cls_dict=cls_dict,
                df1=df1,
                df2=df2,
                tcga_subtypes=tcgaTypes,
                test_indices_dict=test_indices_dict,
                tissues=tissues,
                device=device,
                dtype=dtype,
                seed=seed,
                dim=dim,
                save_rotation=args.save_rotation)
            
            print(f"Completed Dimension {dim} and Seed {seed}. Saving Results...")
            anchor_df_list.setdefault(str(dim), {})[str(seed)] = df_long.to_dict(orient="records")

            try:
                doc_partial = {
                    "description": "Genesplit learning curves from increasing number of alignment points (per-tissue, 10-fold)",
                    "source": "genesplit_alignment_learning_curve",
                    "data": anchor_df_list,}
                
                with open(checkpoint_path, "w") as handle:
                    json.dump(doc_partial, handle)
            except Exception as e:
                print(f"Error writing checkpoint {checkpoint_path}: {e}")

    doc = {
        "description": "Genesplit learning curves from increasing number of alignment points (per-tissue, 10-fold)",
        "source": "genesplit_alignment_learning_curve",
        "data": anchor_df_list}
    try:
        with open(checkpoint_path, "w") as handle:
            json.dump(doc, handle)
    except Exception as e:
        print(f"Error writing final results to {checkpoint_path}: {e}")

if __name__ == "__main__":
    __main__()
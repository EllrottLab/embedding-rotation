#!/usr/bin/env python

import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(".."))
import torch
from embkit import dataframe_tensor, tensor_dataframe, get_device
from embkit.models.ffnn import FFNN
from embkit.factory import Layer, LayerList
from embkit.optimize import fit
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
import common
from embkit import factory
from embkit.align import procrustes_scale_centered
import embkit.models.vae.vae
import argparse

def get_args():
    parser = argparse.ArgumentParser(description="FFNN vs Rotation Learning Curves for Cross-Modality Transfer Learning. Note: This script is computationally expensive.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model size (latent dim) to evaluate (Ex: 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42,123,456,789,101112], help="List of random seeds for reproducibility of anchor sampling and RF training.")  # Matches gene_split - we are splitting data on a single dataset
    parser.add_argument("-rp", "--repeats", type=int, default=10, help="Number of repeats (anchor sampling).")  # Matches repeats from cross-cohort and gene_split
    parser.add_argument("-rg", "--experiment_range", nargs="+", type=int, default=(list(range(10, 100, 10)) + list(range(100, 1001, 100)) + list(range(2000, 4001, 1000))), help="List of anchor counts to evaluate, log-scaled (Ex: 10, 20, ..., 100, 200, ..., 1000, 2000, 3000, 4000). The full per-fold training pool size (80% split across 26 cancers) is always appended as the final count, and counts above it are dropped.")
    parser.add_argument("-o", "--output_dir", type=str, default="../results/cross_modality/", help="Directory to save results (default: ../results).")
    return parser.parse_args()

def train_transfer_classifier(X, y, samples, seed=42): # Broken apart to re-use RF for NN and Rot
    cls = RandomForestClassifier(random_state=seed)
    cls.fit(X.loc[samples], y[samples])
    return cls

def eval_transfer(cls, T, y, samples):
    preds = cls.predict( T.loc[samples] )
    labels = y[samples]
    s = balanced_accuracy_score(labels, preds)
    f = f1_score(labels, preds, average="weighted")
    return {"balanced_accuracy" : s, "f1":f, "correct" : sum(labels == preds), "total" : len(labels) }

def verify_output_paths(outdir): # Touch every output path so we fail before computation
    output_files = [
        "stats.all_points_rmsd.tsv",
        "stats.rppa_nn.tsv", "stats.rna_nn.tsv",
        "stats.rppa_rot.tsv", "stats.rna_rot.tsv",
        "stats.rppa_benchmark.tsv", "stats.rna_benchmark.tsv",
        "stats.rppa_nn_embedded.tsv", "stats.rna_nn_embedded.tsv",
        "stats.rppa_rot_embedded.tsv", "stats.rna_rot_embedded.tsv",
        "stats.rppa_benchmark_embedded.tsv", "stats.rna_benchmark_embedded.tsv"]
    for fname in output_files:
        with open(f"{outdir}{fname}", "a"):
            pass

def main():
    args = get_args()
    outdir = args.output_dir
    os.makedirs(outdir, exist_ok=True)
    verify_output_paths(outdir)
    device = get_device()
    dtype=torch.float32
    dim = int(args.dim)
    models_dir = args.models_dir

    print("Loading Data and Computing Alignment...")
    rna_df_norm = common.load_tcga_rna()
    rppa_df_norm = common.load_tcga_rppa()

    sample_isect = rna_df_norm.index.intersection(rppa_df_norm.index)
    rna_df_tensor = dataframe_tensor(rna_df_norm.loc[sample_isect])
    rppa_df_tensor = dataframe_tensor(rppa_df_norm.loc[sample_isect])

    rppa_layers = LayerList([
        Layer(5120),
        Layer(1024),
        Layer(rppa_df_norm.shape[1]) # RPPA Feature Count
    ])

    rna_layers = LayerList([
        Layer(5120),
        Layer(1024),
        Layer(rna_df_norm.shape[1]) # RNA Feature Count
    ])

    embedded_layers = LayerList([
        Layer(5120),
        Layer(1024),
        Layer(dim) # Latent Dim (Embedded/ No Decode)
    ])

    print(f"Loading Models for {dim} Latent Dims...")
    rna_model = factory.load(f"{models_dir}/tcga.rna_tumor.{dim}.model", device=device, dtype=dtype)
    rna_model.to(device)
    rna_model.eval()
    rppa_model = factory.load(f"{models_dir}/tcga.rppa_tumor.{dim}.model", device=device, dtype=dtype)
    rppa_model.to(device)
    rppa_model.eval()

    with torch.no_grad(): #Embedding
        rna_embedded = rna_model.encode(rna_df_tensor)
        rppa_embedded = rppa_model.encode(rppa_df_tensor)

    rna_embedded_df = tensor_dataframe(rna_embedded, index=sample_isect) # Embedded-space classifier training targets (no decode)
    rppa_embedded_df = tensor_dataframe(rppa_embedded, index=sample_isect)

    print("Computing Ceiling (every sample as anchor)...")
    rna_rppa_R_all, rna_rppa_k_all, rna_rppa_x_all, rna_rppa_y_all, _ = procrustes_scale_centered(rna_embedded.cpu().numpy(), rppa_embedded.cpu().numpy())
    rppa_rna_R_all, rppa_rna_k_all, rppa_rna_x_all, rppa_rna_y_all, _ = procrustes_scale_centered(rppa_embedded.cpu().numpy(), rna_embedded.cpu().numpy())
    rna_rppa_x_all = torch.tensor(rna_rppa_x_all, dtype=dtype).to(device)
    rna_rppa_y_all = torch.tensor(rna_rppa_y_all, dtype=dtype).to(device)
    rppa_rna_x_all = torch.tensor(rppa_rna_x_all, dtype=dtype).to(device)
    rppa_rna_y_all = torch.tensor(rppa_rna_y_all, dtype=dtype).to(device)
    rna_rppa_rot_all = (torch.matmul(rna_embedded - rna_rppa_x_all, torch.tensor(rna_rppa_R_all, dtype=dtype).to(device)) * torch.tensor(rna_rppa_k_all, dtype=dtype).to(device)) + rna_rppa_y_all
    rppa_rna_rot_all = (torch.matmul(rppa_embedded - rppa_rna_x_all, torch.tensor(rppa_rna_R_all, dtype=dtype).to(device)) * torch.tensor(rppa_rna_k_all, dtype=dtype).to(device)) + rppa_rna_y_all

    with torch.no_grad():
        rppa_rot_all_out = pd.DataFrame(rppa_model.decoder(rna_rppa_rot_all).cpu().numpy(), index=sample_isect, columns=rppa_df_norm.columns)
        rna_rot_all_out = pd.DataFrame(rna_model.decoder(rppa_rna_rot_all).cpu().numpy(), index=sample_isect, columns=rna_df_norm.columns)

    all_points_rmsd = pd.DataFrame({
        "direction": ["rna_to_rppa", "rppa_to_rna", "rna_to_rppa_embedded", "rppa_to_rna_embedded"],
        "rmsd": [
            common.rmsd(rppa_df_norm.loc[sample_isect].values, rppa_rot_all_out.values),
            common.rmsd(rna_df_norm.loc[sample_isect].values, rna_rot_all_out.values),
            common.rmsd(rppa_embedded_df.values, rna_rppa_rot_all.cpu().numpy()),
            common.rmsd(rna_embedded_df.values, rppa_rna_rot_all.cpu().numpy())]})
    all_points_rmsd.to_csv(f"{outdir}stats.all_points_rmsd.tsv", sep="\t", index=False)

    rppa_rot_m = {}
    rna_rot_m = {}
    rppa_nn_m = {}
    rna_nn_m = {}
    rppa_benchmark_m = {}
    rna_benchmark_m = {}
    rppa_rot_embedded_m = {}
    rna_rot_embedded_m = {}
    rppa_nn_embedded_m = {}
    rna_nn_embedded_m = {}
    rppa_benchmark_embedded_m = {}
    rna_benchmark_embedded_m = {}

    tcga_types = common.load_tcga_types()
    cancers = tcga_types.map(lambda x:x.split("_")[0]).unique()

    for snum, rand_seed in enumerate(args.seeds):
        print(f"Running Experiment for Seed {rand_seed} ({snum+1}/{len(args.seeds)})") # Per Seed
        np.random.seed(rand_seed)
        torch.manual_seed(rand_seed)
        torch.cuda.manual_seed_all(rand_seed)
        rppa_cls = {}
        rna_cls = {}
        rppa_cls_embedded = {}
        rna_cls_embedded = {}
        test_indices = {}
        train_indices = {}

        print("Training Classifiers per tissue with 10-fold cross-validation...")
        for c in cancers:
            print(f"\tTraining classifiers for tissue: {c}")
            c_samples = sample_isect.intersection( tcga_types.index[ tcga_types.str.startswith(c) ] )

            rppa_cls_folds, rna_cls_folds, rppa_cls_embedded_folds, rna_cls_embedded_folds, test_idx_folds, train_idx_folds = [], [], [], [], [], []
            for fold_idx in range(10):
                train_idx, test_idx = train_test_split(c_samples, test_size=0.2, random_state=fold_idx, stratify=tcga_types[c_samples]) # new stratify

                rppa_clf = train_transfer_classifier(rppa_df_norm, tcga_types, train_idx, seed = rand_seed + fold_idx)
                rna_clf = train_transfer_classifier(rna_df_norm, tcga_types, train_idx, seed = rand_seed + fold_idx)
                rppa_clf_embedded = train_transfer_classifier(rppa_embedded_df, tcga_types, train_idx, seed = rand_seed + fold_idx)
                rna_clf_embedded = train_transfer_classifier(rna_embedded_df, tcga_types, train_idx, seed = rand_seed + fold_idx)

                rppa_benchmark_m[c, fold_idx, rand_seed] = eval_transfer(rppa_clf, rppa_df_norm, tcga_types, test_idx)
                rna_benchmark_m[c, fold_idx, rand_seed] = eval_transfer(rna_clf, rna_df_norm, tcga_types, test_idx)
                rppa_benchmark_embedded_m[c, fold_idx, rand_seed] = eval_transfer(rppa_clf_embedded, rppa_embedded_df, tcga_types, test_idx)
                rna_benchmark_embedded_m[c, fold_idx, rand_seed] = eval_transfer(rna_clf_embedded, rna_embedded_df, tcga_types, test_idx)

                rppa_cls_folds.append(rppa_clf)
                rna_cls_folds.append(rna_clf)
                rppa_cls_embedded_folds.append(rppa_clf_embedded)
                rna_cls_embedded_folds.append(rna_clf_embedded)
                test_idx_folds.append(test_idx)
                train_idx_folds.append(train_idx)

            rppa_cls[c] = rppa_cls_folds
            rna_cls[c] = rna_cls_folds
            rppa_cls_embedded[c] = rppa_cls_embedded_folds
            rna_cls_embedded[c] = rna_cls_embedded_folds
            test_indices[c] = test_idx_folds
            train_indices[c] = train_idx_folds

        train_pool_by_fold = []
        for fold_idx in range(10):
            pool = pd.Index([])
            for c in cancers:
                pool = pool.union(train_indices[c][fold_idx])
            train_pool_by_fold.append(pool)

        full_pool = min(len(pool) for pool in train_pool_by_fold) # Max anchors/samples the 10-fold split supports (equal across folds)
        anchor_range = [a for a in args.experiment_range if a < full_pool] + [full_pool]
        print(f"Full per-fold training pool: {full_pool} samples (final anchor count)")

        print("Running Anchor Experiment...")
        for anchors in anchor_range:
            for repeat_idx in range(args.repeats): # Repeats, matching cross-cohort and gene_split
                for fold_idx in range(10):
                    anchor_samples = np.random.choice(train_pool_by_fold[fold_idx], anchors, replace = False) # Save Anchors
                    alignSet = sample_isect.get_indexer(anchor_samples)

                    rna_rppa_R, rna_rppa_k, rna_rppa_x, rna_rppa_y, _ = procrustes_scale_centered(rna_embedded[alignSet].cpu().numpy(), rppa_embedded[alignSet].cpu().numpy())
                    rppa_rna_R, rppa_rna_k, rppa_rna_x, rppa_rna_y, _ = procrustes_scale_centered(rppa_embedded[alignSet].cpu().numpy(), rna_embedded[alignSet].cpu().numpy())
                    rna_rppa_x = torch.tensor(rna_rppa_x, dtype = dtype).to(device)
                    rna_rppa_y = torch.tensor(rna_rppa_y, dtype = dtype).to(device)
                    rppa_rna_x = torch.tensor(rppa_rna_x, dtype = dtype).to(device)
                    rppa_rna_y = torch.tensor(rppa_rna_y, dtype = dtype).to(device)
                    rna_rppa_rot = (torch.matmul(rna_embedded - rna_rppa_x, torch.tensor(rna_rppa_R, dtype = dtype).to(device)) * torch.tensor(rna_rppa_k, dtype = dtype).to(device)) + rna_rppa_y # Rot Work
                    rppa_rna_rot = (torch.matmul(rppa_embedded - rppa_rna_x, torch.tensor(rppa_rna_R, dtype = dtype).to(device)) * torch.tensor(rppa_rna_k, dtype = dtype).to(device)) + rppa_rna_y

                    with torch.no_grad(): # Decoding
                        rppa_rot_out = pd.DataFrame(rppa_model.decoder(rna_rppa_rot).cpu().numpy(), index = sample_isect, columns = rppa_df_norm.columns)
                        rna_rot_out = pd.DataFrame(rna_model.decoder(rppa_rna_rot).cpu().numpy(), index = sample_isect, columns = rna_df_norm.columns)

                    rppa_rot_embedded_out = tensor_dataframe(rna_rppa_rot, index = sample_isect) # No decode
                    rna_rot_embedded_out = tensor_dataframe(rppa_rna_rot, index = sample_isect)

                    for c in cancers:
                        test_idx = test_indices[c][fold_idx]
                        rppa_rot_tt = eval_transfer(rppa_cls[c][fold_idx], rppa_rot_out, tcga_types, test_idx)
                        rppa_rot_corr = rppa_rot_out.loc[test_idx].corrwith(rppa_df_norm.loc[test_idx], axis = 1).mean()
                        rppa_rot_tt["correlation"] = rppa_rot_corr
                        rppa_rot_tt["rmsd"] = common.rmsd(rppa_df_norm.loc[test_idx].values, rppa_rot_out.loc[test_idx].values)
                        rppa_rot_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rppa_rot_tt

                        rna_rot_tt = eval_transfer(rna_cls[c][fold_idx], rna_rot_out, tcga_types, test_idx)
                        rna_rot_corr = rna_rot_out.loc[test_idx].corrwith(rna_df_norm.loc[test_idx], axis = 1).mean()
                        rna_rot_tt["correlation"] = rna_rot_corr
                        rna_rot_tt["rmsd"] = common.rmsd(rna_df_norm.loc[test_idx].values, rna_rot_out.loc[test_idx].values)
                        rna_rot_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rna_rot_tt

                        rppa_rot_embedded_tt = eval_transfer(rppa_cls_embedded[c][fold_idx], rppa_rot_embedded_out, tcga_types, test_idx)
                        rppa_rot_embedded_corr = rppa_rot_embedded_out.loc[test_idx].corrwith(rppa_embedded_df.loc[test_idx], axis = 1).mean()
                        rppa_rot_embedded_tt["correlation"] = rppa_rot_embedded_corr
                        rppa_rot_embedded_tt["rmsd"] = common.rmsd(rppa_embedded_df.loc[test_idx].values, rppa_rot_embedded_out.loc[test_idx].values)
                        rppa_rot_embedded_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rppa_rot_embedded_tt

                        rna_rot_embedded_tt = eval_transfer(rna_cls_embedded[c][fold_idx], rna_rot_embedded_out, tcga_types, test_idx)
                        rna_rot_embedded_corr = rna_rot_embedded_out.loc[test_idx].corrwith(rna_embedded_df.loc[test_idx], axis = 1).mean()
                        rna_rot_embedded_tt["correlation"] = rna_rot_embedded_corr
                        rna_rot_embedded_tt["rmsd"] = common.rmsd(rna_embedded_df.loc[test_idx].values, rna_rot_embedded_out.loc[test_idx].values)
                        rna_rot_embedded_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rna_rot_embedded_tt

                    rna_anchor_tensor = dataframe_tensor(rna_df_norm.loc[anchor_samples], device="cpu") # (same anchor_samples as the rotation above)
                    rppa_anchor_tensor = dataframe_tensor(rppa_df_norm.loc[anchor_samples], device="cpu")

                    # Local seed keyed on (anchors, repeat_idx, fold_idx)
                    local_seed = rand_seed + anchors * 10_000 + repeat_idx * 100 + fold_idx * 10

                    torch.manual_seed(local_seed)
                    rppa_nn = FFNN(rna_anchor_tensor.shape[1], rppa_anchor_tensor.shape[1], rppa_layers) # Feature Space FFNN (raw)
                    fit(rppa_nn, rna_anchor_tensor, rppa_anchor_tensor, epochs=100)
                    torch.manual_seed(local_seed + 1)
                    rna_nn = FFNN(rppa_anchor_tensor.shape[1], rna_anchor_tensor.shape[1], rna_layers)
                    fit(rna_nn, rppa_anchor_tensor, rna_anchor_tensor, epochs=100)

                    with torch.no_grad():
                        rppa_pred = tensor_dataframe(rppa_nn(rna_df_tensor), index=sample_isect, columns=rppa_df_norm.columns)
                        rna_pred = tensor_dataframe(rna_nn(rppa_df_tensor), index=sample_isect, columns=rna_df_norm.columns)

                    rna_anchor_tensor_embedded = rna_embedded[alignSet].detach().cpu() # (same anchor_samples, mapped through the embeddings instead of raw features)
                    rppa_anchor_tensor_embedded = rppa_embedded[alignSet].detach().cpu()

                    torch.manual_seed(local_seed + 2)
                    rppa_nn_embedded = FFNN(rna_anchor_tensor_embedded.shape[1], rppa_anchor_tensor_embedded.shape[1], embedded_layers) # Embedded FFNN
                    fit(rppa_nn_embedded, rna_anchor_tensor_embedded, rppa_anchor_tensor_embedded, epochs=100)
                    torch.manual_seed(local_seed + 3)
                    rna_nn_embedded = FFNN(rppa_anchor_tensor_embedded.shape[1], rna_anchor_tensor_embedded.shape[1], embedded_layers)
                    fit(rna_nn_embedded, rppa_anchor_tensor_embedded, rna_anchor_tensor_embedded, epochs=100)

                    with torch.no_grad():
                        rppa_pred_embedded = tensor_dataframe(rppa_nn_embedded(rna_embedded), index=sample_isect)
                        rna_pred_embedded = tensor_dataframe(rna_nn_embedded(rppa_embedded), index=sample_isect)

                    for c in cancers:
                        test_idx = test_indices[c][fold_idx]
                        rppa_nn_tt = eval_transfer(rppa_cls[c][fold_idx], rppa_pred, tcga_types, test_idx)
                        rppa_nn_cor = rppa_pred.loc[test_idx].corrwith(rppa_df_norm.loc[test_idx], axis=1).mean()
                        rppa_nn_tt["correlation"] = rppa_nn_cor
                        rppa_nn_tt["rmsd"] = common.rmsd(rppa_df_norm.loc[test_idx].values, rppa_pred.loc[test_idx].values)
                        rppa_nn_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rppa_nn_tt

                        rna_nn_tt = eval_transfer(rna_cls[c][fold_idx], rna_pred, tcga_types, test_idx)
                        rna_nn_cor = rna_pred.loc[test_idx].corrwith(rna_df_norm.loc[test_idx], axis=1).mean()
                        rna_nn_tt["correlation"] = rna_nn_cor
                        rna_nn_tt["rmsd"] = common.rmsd(rna_df_norm.loc[test_idx].values, rna_pred.loc[test_idx].values)
                        rna_nn_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rna_nn_tt

                        rppa_nn_embedded_tt = eval_transfer(rppa_cls_embedded[c][fold_idx], rppa_pred_embedded, tcga_types, test_idx)
                        rppa_nn_embedded_cor = rppa_pred_embedded.loc[test_idx].corrwith(rppa_embedded_df.loc[test_idx], axis=1).mean()
                        rppa_nn_embedded_tt["correlation"] = rppa_nn_embedded_cor
                        rppa_nn_embedded_tt["rmsd"] = common.rmsd(rppa_embedded_df.loc[test_idx].values, rppa_pred_embedded.loc[test_idx].values)
                        rppa_nn_embedded_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rppa_nn_embedded_tt

                        rna_nn_embedded_tt = eval_transfer(rna_cls_embedded[c][fold_idx], rna_pred_embedded, tcga_types, test_idx)
                        rna_nn_embedded_cor = rna_pred_embedded.loc[test_idx].corrwith(rna_embedded_df.loc[test_idx], axis=1).mean()
                        rna_nn_embedded_tt["correlation"] = rna_nn_embedded_cor
                        rna_nn_embedded_tt["rmsd"] = common.rmsd(rna_embedded_df.loc[test_idx].values, rna_pred_embedded.loc[test_idx].values)
                        rna_nn_embedded_m[c, anchors, repeat_idx, fold_idx, rand_seed] = rna_nn_embedded_tt

    print("Completed All Seeds. Saving Results...")
    rppa_rot_mdf = pd.DataFrame(rppa_rot_m).T
    rppa_rot_mdf.index = rppa_rot_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rppa_rot_mdf = rppa_rot_mdf.sort_values("f1")
    rna_rot_mdf = pd.DataFrame(rna_rot_m).T
    rna_rot_mdf.index = rna_rot_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rna_rot_mdf = rna_rot_mdf.sort_values("f1")
    rppa_nn_mdf = pd.DataFrame(rppa_nn_m).T
    rppa_nn_mdf.index = rppa_nn_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rppa_nn_mdf = rppa_nn_mdf.sort_values("f1")
    rna_nn_mdf = pd.DataFrame(rna_nn_m).T
    rna_nn_mdf.index = rna_nn_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rna_nn_mdf = rna_nn_mdf.sort_values("f1")
    rppa_benchmark_mdf = pd.DataFrame(rppa_benchmark_m).T
    rppa_benchmark_mdf.index = rppa_benchmark_mdf.index.set_names(["cancer", "fold", "seed"])
    rppa_benchmark_mdf = rppa_benchmark_mdf.sort_values("f1")
    rna_benchmark_mdf = pd.DataFrame(rna_benchmark_m).T
    rna_benchmark_mdf.index = rna_benchmark_mdf.index.set_names(["cancer", "fold", "seed"])
    rna_benchmark_mdf = rna_benchmark_mdf.sort_values("f1")
    rppa_rot_embedded_mdf = pd.DataFrame(rppa_rot_embedded_m).T
    rppa_rot_embedded_mdf.index = rppa_rot_embedded_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rppa_rot_embedded_mdf = rppa_rot_embedded_mdf.sort_values("f1")
    rna_rot_embedded_mdf = pd.DataFrame(rna_rot_embedded_m).T
    rna_rot_embedded_mdf.index = rna_rot_embedded_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rna_rot_embedded_mdf = rna_rot_embedded_mdf.sort_values("f1")
    rppa_nn_embedded_mdf = pd.DataFrame(rppa_nn_embedded_m).T
    rppa_nn_embedded_mdf.index = rppa_nn_embedded_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rppa_nn_embedded_mdf = rppa_nn_embedded_mdf.sort_values("f1")
    rna_nn_embedded_mdf = pd.DataFrame(rna_nn_embedded_m).T
    rna_nn_embedded_mdf.index = rna_nn_embedded_mdf.index.set_names(["cancer", "anchors", "repeat", "fold", "seed"])
    rna_nn_embedded_mdf = rna_nn_embedded_mdf.sort_values("f1")
    rppa_benchmark_embedded_mdf = pd.DataFrame(rppa_benchmark_embedded_m).T
    rppa_benchmark_embedded_mdf.index = rppa_benchmark_embedded_mdf.index.set_names(["cancer", "fold", "seed"])
    rppa_benchmark_embedded_mdf = rppa_benchmark_embedded_mdf.sort_values("f1")
    rna_benchmark_embedded_mdf = pd.DataFrame(rna_benchmark_embedded_m).T
    rna_benchmark_embedded_mdf.index = rna_benchmark_embedded_mdf.index.set_names(["cancer", "fold", "seed"])
    rna_benchmark_embedded_mdf = rna_benchmark_embedded_mdf.sort_values("f1")

    rppa_nn_mdf.to_csv(f"{outdir}stats.rppa_nn.tsv", sep = "\t")
    rna_nn_mdf.to_csv(f"{outdir}stats.rna_nn.tsv", sep = "\t")
    rppa_rot_mdf.to_csv(f"{outdir}stats.rppa_rot.tsv", sep = "\t")
    rna_rot_mdf.to_csv(f"{outdir}stats.rna_rot.tsv", sep = "\t")
    rppa_benchmark_mdf.to_csv(f"{outdir}stats.rppa_benchmark.tsv", sep = "\t")
    rna_benchmark_mdf.to_csv(f"{outdir}stats.rna_benchmark.tsv", sep = "\t")

    rppa_nn_embedded_mdf.to_csv(f"{outdir}stats.rppa_nn_embedded.tsv", sep = "\t")
    rna_nn_embedded_mdf.to_csv(f"{outdir}stats.rna_nn_embedded.tsv", sep = "\t")
    rppa_rot_embedded_mdf.to_csv(f"{outdir}stats.rppa_rot_embedded.tsv", sep = "\t")
    rna_rot_embedded_mdf.to_csv(f"{outdir}stats.rna_rot_embedded.tsv", sep = "\t")
    rppa_benchmark_embedded_mdf.to_csv(f"{outdir}stats.rppa_benchmark_embedded.tsv", sep = "\t")
    rna_benchmark_embedded_mdf.to_csv(f"{outdir}stats.rna_benchmark_embedded.tsv", sep = "\t")

if __name__ == "__main__":
    main()

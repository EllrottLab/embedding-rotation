#!/usr/bin/env python

from embkit import dataframe_tensor, get_device, factory
from embkit.align import procrustes_scale
import embkit.models.vae.vae
from sklearn.model_selection import StratifiedKFold
import sys
import os
sys.path.append(os.path.abspath(".."))
import common
import torch
import numpy as np
import pandas as pd
import json
import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Compare imputation RMSD on overlapping (shared) genes vs imputed (unique) genes for the gene-split overlap experiment.")
    parser.add_argument("-d", "--dim", type=int, default=1024, help="Latent dimension of the trained models.")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/imputation", help="Path to models/split-data directory (output of build_impute_models.nf).")
    parser.add_argument("-se", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112] + list(range(1, 21)), help="Seeds to evaluate.")
    parser.add_argument("-ov", "--overlaps", nargs="+", type=int, default=[10, 25, 50, 75, 90], help="Overlap percentages to evaluate.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors per fold for Procrustes alignment (default: 400).")
    parser.add_argument("-o", "--outfile", type=str, default="../results/imputation/tcga_imputation_overlap_rmsd.json", help="Path to JSON file to write output to.")
    return parser.parse_args()

def run_imputation_test(models_dir, seed, overlap, dim, anchors, tcgaTypes, device, dtype):
    prefix = f"{models_dir}/gene_split_{seed}_overlap{overlap}"

    df1 = common.load_expminmax_df(f"{prefix}.set1.tsv").rename(index=lambda x: x[:12])
    df2 = common.load_expminmax_df(f"{prefix}.set2.tsv").rename(index=lambda x: x[:12])

    with open(f"{prefix}.shared.tsv") as handle:
        shared_genes = [line.strip() for line in handle if line.strip()]
    imputed_genes = [g for g in df2.columns if g not in set(shared_genes)] # Track for RMSD Calc

    isect = tcgaTypes.index.intersection(df1.index)
    df1, df2 = df1.loc[isect], df2.loc[isect]
    seedTypes = tcgaTypes[isect]
    tissueMap = seedTypes.map(lambda x: x.split("_")[0])
    tissues = tissueMap.unique()
    full_pool = df1.index

    model1 = factory.load(f"{prefix}.set1.{dim}.model", device=device, dtype=dtype)
    model1.eval()
    model2 = factory.load(f"{prefix}.set2.{dim}.model", device=device, dtype=dtype)
    model2.eval()

    df1Tensor = dataframe_tensor(df1, device=device, dtype=dtype)
    df2Tensor = dataframe_tensor(df2, device=device, dtype=dtype)
    with torch.no_grad():
        df1Embedded = model1.encode(df1Tensor)
        df2Embedded = model2.encode(df2Tensor)

    # 5-fold, mirroring Figure_1_pancan_performance.py
    np.random.seed(seed)
    n_splits = 5
    train_pool_by_fold = [pd.Index([]) for _ in range(n_splits)]
    test_pool_by_fold = [pd.Index([]) for _ in range(n_splits)]
    for t in tissues:
        curSet = tissueMap[tissueMap == t].index
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_i, (train, test) in enumerate(kf.split(curSet, seedTypes[curSet])):
            train_pool_by_fold[fold_i] = train_pool_by_fold[fold_i].union(curSet[train])
            test_pool_by_fold[fold_i] = test_pool_by_fold[fold_i].union(curSet[test])

    rotated_decoded = []
    for fold_i in range(n_splits):
        anchor_samples = np.random.choice(train_pool_by_fold[fold_i], anchors, replace=False)
        anchor_pos = full_pool.get_indexer(anchor_samples)

        R, k, S = procrustes_scale(df1Embedded[anchor_pos].cpu().numpy(), df2Embedded[anchor_pos].cpu().numpy())
        rotated = torch.matmul(df1Embedded, torch.tensor(R, dtype=dtype).to(device)) * torch.tensor(k, dtype=dtype).to(device)

        with torch.no_grad():
            rotated_decoded.append(pd.DataFrame(model2.decoder(rotated).cpu().numpy(), index=df1.index, columns=df2.columns))

    model1ToDF2_heldout = pd.concat([rotated_decoded[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]

    del model1, model2 # CLEAR MEM
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "overlap": overlap,
        "dim": dim,
        "anchors": anchors,
        "n_samples": len(full_pool),
        "n_shared": len(shared_genes),
        "n_imputed": len(imputed_genes),
        "overlap_rmsd": float(common.rmsd(df2[shared_genes].values, model1ToDF2_heldout[shared_genes].values)),
        "imputed_rmsd": float(common.rmsd(df2[imputed_genes].values, model1ToDF2_heldout[imputed_genes].values))}

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    tcgaTypes = common.load_tcga_types()

    outpath = args.outfile
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    rows = []
    for overlap in args.overlaps:
        for seed in args.seeds:
            print(f"Running overlap={overlap}% seed={seed}...")
            row = run_imputation_test(args.models_dir, seed, overlap, args.dim, args.anchors, tcgaTypes, device, dtype)
            rows.append(row)
            print(f"\t Δ RMSD (imputed from overlap):{row['imputed_rmsd'] - row['overlap_rmsd']:.4f}\n\t % Increase RMSD (imputed from overlap):{(row['imputed_rmsd'] / row['overlap_rmsd'] -1) * 100 :.4f}")

            try:
                doc = {
                    "description": "Imputation RMSD: overlapping (shared) genes vs imputed (unique) genes, gene-split overlap experiment. Held-out per-fold rotation (5-fold, tissue-stratified), mirroring Figure_1_pancan_performance.py.",
                    "source": "gene_split_impute",
                    "data": rows}
                with open(outpath, "w") as handle: # Do we want json insteaf of tsv?
                    json.dump(doc, handle)
            except Exception as e:
                print(f"Error writing checkpoint {outpath}: {e}")

if __name__ == "__main__":
    __main__()

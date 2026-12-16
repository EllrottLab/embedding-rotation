#!/usr/bin/env python

import pandas as pd
from embkit import dataframe_tensor, get_device, factory
from embkit.align import procrustes_scale_centered
import embkit.models.vae.vae
from sklearn.model_selection import StratifiedKFold
import sys
import os
sys.path.append(os.path.abspath(".."))
import common
import torch
import numpy as np
import json
import argparse
from scipy import stats
from statsmodels.stats.multitest import multipletests

def get_args():
    parser = argparse.ArgumentParser(description="Compare imputation RMSD on overlapping (shared) genes vs imputed (unique) genes for the gene-split overlap experiment.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Latent dimension of the trained models.")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/imputation", help="Path to models/split-data directory (output of build_impute_models.nf).")
    parser.add_argument("-se", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112] + list(range(1, 21)), help="Seeds to evaluate.")
    parser.add_argument("-ov", "--overlaps", nargs="+", type=int, default=[10, 25, 50, 75, 90], help="Overlap percentages to evaluate.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors per fold for Procrustes alignment (default: 400).")
    parser.add_argument("-o", "--outfile", type=str, default="../results/gene_split_impute/tcga_imputation_overlap_rmsd.json", help="Path to JSON file to write output to.")
    parser.add_argument("--savestats", action="store_true", help="Save the per-overlap significance stats as TSV to ../results/reported_stats (flag).")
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

    model1 = factory.load(f"{models_dir}/TCGA-SETA-RNA-AE-{dim}-{seed}-O{overlap}.model", device=device, dtype=dtype)
    model1.eval()
    model2 = factory.load(f"{models_dir}/TCGA-SETB-RNA-AE-{dim}-{seed}-O{overlap}.model", device=device, dtype=dtype)
    model2.eval()

    df1Tensor = dataframe_tensor(df1, device=device, dtype=dtype)
    df2Tensor = dataframe_tensor(df2, device=device, dtype=dtype)
    with torch.no_grad():
        df1Embedded = model1.encode(df1Tensor)
        df2Embedded = model2.encode(df2Tensor)

    # 5-fold, mirroring gene_split_transform.py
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

        R, k, x, y, _ = procrustes_scale_centered(df1Embedded[anchor_pos].cpu().numpy(), df2Embedded[anchor_pos].cpu().numpy())
        x = torch.tensor(x, dtype=dtype).to(device)
        y = torch.tensor(y, dtype=dtype).to(device)
        rotated = (torch.matmul(df1Embedded - x, torch.tensor(R, dtype=dtype).to(device)) * torch.tensor(k, dtype=dtype).to(device)) + y

        with torch.no_grad():
            rotated_decoded.append(pd.DataFrame(model2.decoder(rotated).cpu().numpy(), index=df1.index, columns=df2.columns))

    model1ToDF2_heldout = pd.concat([rotated_decoded[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]

    naive_frames = [] # No-information reference: each imputed gene predicted by its mean over the fold's training pool
    for fold_i in range(n_splits):
        train_means = df2.loc[train_pool_by_fold[fold_i], imputed_genes].mean()
        test_samples = test_pool_by_fold[fold_i]
        naive_frames.append(pd.DataFrame([train_means.values] * len(test_samples), index=test_samples, columns=imputed_genes))
    naive_heldout = pd.concat(naive_frames).loc[df1.index]

    del model1, model2 # CLEAR MEM
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "overlap": overlap,
        "dim": dim,
        "num_anchors": anchors,
        "n_samples": len(full_pool),
        "n_overlap": len(shared_genes),
        "n_imputed": len(imputed_genes),
        "overlap_rmsd": float(common.rmsd(df2[shared_genes].values, model1ToDF2_heldout[shared_genes].values)),
        "imputed_rmsd": float(common.rmsd(df2[imputed_genes].values, model1ToDF2_heldout[imputed_genes].values)),
        "naive_imputed_rmsd": float(common.rmsd(df2[imputed_genes].values, naive_heldout[imputed_genes].values))}

def report_imp_stats(rows, savestats=False):
    '''Per-overlap-level paired comparison of imputed (unique-gene) vs overlap (shared-gene)'''
    df = pd.DataFrame(rows)
    results = {}

    for overlap, g in df.groupby("overlap"):
        diffs = g["imputed_rmsd"].values - g["overlap_rmsd"].values
        t_stat, p_val = stats.ttest_rel(g["imputed_rmsd"], g["overlap_rmsd"])
        results[overlap] = {
            "n_overlap": g["n_overlap"].iloc[0],
            "n_imputed": g["n_imputed"].iloc[0],
            "overlap_rmsd_mean": g["overlap_rmsd"].mean(),
            "overlap_rmsd_se": g["overlap_rmsd"].sem(),
            "imputed_rmsd_mean": g["imputed_rmsd"].mean(),
            "imputed_rmsd_se": g["imputed_rmsd"].sem(),
            "naive_imputed_rmsd_mean": g["naive_imputed_rmsd"].mean(),
            "naive_imputed_rmsd_se": g["naive_imputed_rmsd"].sem(),
            "diff": diffs.mean(),
            "diff_se": diffs.std(ddof=1) / np.sqrt(len(diffs)),
            "t": t_stat,
            "p": p_val,
            "cohen_d": diffs.mean() / diffs.std(ddof=1),
            "n": len(g)}

    _,p_holm,_,_ = multipletests([v["p"] for v in results.values()], method="holm")
    for overlap, p_adj in zip(results.keys(), p_holm):
        results[overlap]["p_holm"] = p_adj

    common.print_header("gene split imputation  imputed vs shared gene RMSD", unit="seed", spread="SE",
                        contrast="imputed - shared (paired)", p_adj=f"holm({len(results)})")
    common.print_table(["overlap", "shared genes", "imputed genes", "shared RMSD", "SE", "imputed RMSD", "SE", "naive imputed RMSD", "SE"],
                       [[f"{overlap}%", r["n_overlap"], r["n_imputed"], common.fmt_num(r["overlap_rmsd_mean"]), common.fmt_num(r["overlap_rmsd_se"]),
                         common.fmt_num(r["imputed_rmsd_mean"]), common.fmt_num(r["imputed_rmsd_se"]),
                         common.fmt_num(r["naive_imputed_rmsd_mean"]), common.fmt_num(r["naive_imputed_rmsd_se"])] for overlap, r in results.items()])
    common.print_table(["overlap", "n", "diff", "SE", "rel", "t", "df", "p", "p_adj", "d"],
                       [[f"{overlap}%", r["n"], common.fmt_num(r["diff"], signed=True), common.fmt_num(r["diff_se"]), f"{r['diff'] / r['overlap_rmsd_mean'] * 100:+.1f}%",
                         f"{r['t']:.2f}", r["n"] - 1, common.fmt_p(r["p"]), common.fmt_p(r["p_holm"]), f"{r['cohen_d']:.2f}"] for overlap, r in results.items()])

    overlap_table = pd.DataFrame([{"overlap": k, **v} for k, v in results.items()]).set_index("overlap")

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        overlap_table.to_csv("../results/reported_stats/gene_split_impute_stats.tsv", sep="\t")
        print("Saved ../results/reported_stats/gene_split_impute_stats.tsv")

    return overlap_table

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    tcgaTypes = common.load_tcga_types()

    outpath = args.outfile
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    rows = []
    n_runs = len(args.overlaps) * len(args.seeds)
    for overlap in args.overlaps:
        for seed in args.seeds:
            print(f"Running overlap {overlap}% seed {seed} ({len(rows) + 1}/{n_runs})")
            row = run_imputation_test(args.models_dir, seed, overlap, args.dim, args.anchors, tcgaTypes, device, dtype)
            rows.append(row)
            print(f"\tΔ RMSD (imputed − overlap): {row['imputed_rmsd'] - row['overlap_rmsd']:.4f} ({(row['imputed_rmsd'] / row['overlap_rmsd'] - 1) * 100:+.1f}%)")

            try:
                doc = {
                    "description": "Imputation RMSD: overlapping (shared) genes vs imputed (unique) genes, gene-split overlap experiment. Held-out per-fold rotation (5-fold, tissue-stratified), mirroring gene_split_transform.py.",
                    "source": "gene_split_impute",
                    "data": rows}
                with open(outpath, "w") as handle: # Do we want json insteaf of tsv?
                    json.dump(doc, handle)
                if len(rows) == n_runs: # Final write only; earlier writes are checkpoints
                    print(f"Saved {outpath}")
            except Exception as e:
                print(f"Error writing {outpath}: {e}")

    report_imp_stats(rows, savestats=args.savestats)

if __name__ == "__main__":
    __main__()
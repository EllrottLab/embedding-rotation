#!/usr/bin/env python
#Reference only (not for the paper): the BulkFormer matrix with the no-rotation baseline in the off-diagonal cells (diagonal = native BA), plus a CSV with Procrustes, no-rotation and gain per pair.

import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

import cross_modality_matrix_heatmap_bulkformer as bulkformer_matrix
from cross_modality_matrix_plotting import outfile_arg, BA_RANGE, plot_heatmaps


def get_args():
    parser = argparse.ArgumentParser(description="BulkFormer no-rotation BA matrix and Procrustes-vs-no-rotation table (reference).")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py (must include no_rotation rows for the BulkFormer pairs).")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which rotation condition to compare against no_rotation.")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_heatmap_bulkformer_norotation.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", type=outfile_arg, default="./tables/cross_modality_matrix_heatmap_bulkformer_norotation.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def build_tables(df, condition, order=None, isect_dim=None):
    order = order or bulkformer_matrix.MODALITY_ORDER
    df = df[df["source"].isin(order) & df["target"].isin(order) & (df["source"] != df["target"])]
    if isect_dim is not None:
        df = df[(df["source_dim"] == isect_dim) & (df["target_dim"] == isect_dim)]
    df = df[df["condition"].isin([condition, "no_rotation"])]
    have = df[df["condition"] == "no_rotation"][["source", "target"]].drop_duplicates()
    if len(have) < len(order) * (len(order) - 1):
        raise SystemExit(f"Only {len(have)} of {len(order) * (len(order) - 1)} pairs have no_rotation rows; run the crossmod_matrix_norotation_* jobs in run_experiments.sh, then cross_modality_matrix_combine.py.")

    per_seed = df.groupby(["source", "target", "condition", "seed"])["transfer_test_balanced"].mean().unstack("condition")
    per_seed["gain"] = per_seed[condition] - per_seed["no_rotation"]
    pair = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    pair.columns = [f"{c}_{s}" for c, s in pair.columns]
    pair = pair.rename(columns={
        f"{condition}_mean": "rotation_ba", f"{condition}_std": "rotation_ba_sd",
        "no_rotation_mean": "no_rotation_ba", "no_rotation_std": "no_rotation_ba_sd",
        "gain_mean": "gain", "gain_std": "gain_sd"}).reset_index()

    native = df[df["condition"] == condition].groupby(["target", "seed"])["test_balanced"].mean().groupby("target").agg(["mean", "std"])
    pair["native_ba"] = pair["target"].map(native["mean"])

    mat = pd.DataFrame(np.nan, index=order, columns=order)
    sd = pd.DataFrame(np.nan, index=order, columns=order)
    for _, r in pair.iterrows():
        mat.loc[r["source"], r["target"]] = r["no_rotation_ba"]
        sd.loc[r["source"], r["target"]] = r["no_rotation_ba_sd"]
    for t in order:
        mat.loc[t, t] = native.loc[t, "mean"]
        sd.loc[t, t] = native.loc[t, "std"]
    return mat, sd, pair


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat, sd, pair = build_tables(df, args.condition)

    print("No-rotation BA matrix (rows = source, cols = target, diagonal = native BA):")
    print(mat.round(3).to_string())
    gain = pair.pivot(index="source", columns="target", values="gain").reindex(index=bulkformer_matrix.MODALITY_ORDER, columns=bulkformer_matrix.MODALITY_ORDER)
    print("\nProcrustes gain over no rotation (rows = source, cols = target):")
    print(gain.round(3).to_string())

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    # No-rotation cells sit just under the shared BA_RANGE floor, so clip to keep the same colors as the BulkFormer matrix.
    plot_heatmaps([(mat, sd, "Source")], Normalize(*BA_RANGE, clip=True), bulkformer_matrix.LABELS, "Target", args.outfile)


if __name__ == "__main__":
    main()

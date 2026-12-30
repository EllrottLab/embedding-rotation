#!/usr/bin/env python
#GigaPath vs GigaPath-attn motif: two 2x6 strips (WSI embedding as source / as target) instead of the full 6x6 matrix, since the RNA/Meth/RPPA/BF-93M corner is already covered by the omics matrix.

import argparse
import os

import numpy as np
import pandas as pd

from cross_modality_matrix_plotting import outfile_arg, omics_labels, plot_heatmaps, shared_norm

ALL_MODALITIES = ["rna", "meth", "rppa", "bf93m", "gigapath", "gigapath_attn"]
WSI_MODALITIES = ["gigapath", "gigapath_attn"]
FLEXIBLE_DIM_MODALITIES = {"rna", "meth", "rppa"}
FIXED_LABELS = {"bf93m": "BF-93M", "gigapath": "GigaPath", "gigapath_attn": "GigaPath-attn"}


def get_args():
    parser = argparse.ArgumentParser(description="GigaPath/GigaPath-attn cross-modality BA motif: transfer BA in/out of the two WSI embeddings only.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py.")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which condition column value to use.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (default: 512; BF-93M is fixed at 512, GigaPath at 768).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_gigapath.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", type=outfile_arg, default="./tables/cross_modality_matrix_gigapath.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def build_tables(df, condition, isect_dim):
    df = df[(df["condition"] == condition) & df["source"].isin(ALL_MODALITIES) & df["target"].isin(ALL_MODALITIES)].copy()
    df = df[df["source"].isin(WSI_MODALITIES) | df["target"].isin(WSI_MODALITIES)]
    src_ok = ~df["source"].isin(FLEXIBLE_DIM_MODALITIES) | (df["source_dim"] == isect_dim)
    tgt_ok = ~df["target"].isin(FLEXIBLE_DIM_MODALITIES) | (df["target_dim"] == isect_dim)
    df = df[src_ok & tgt_ok]

    per_seed = df.groupby(["source", "target", "seed"])[["transfer_test_balanced", "test_balanced"]].mean()
    pair = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    pair.columns = [f"{m}_{s}" for m, s in pair.columns]
    pair = pair.rename(columns={
        "transfer_test_balanced_mean": "transfer_ba", "transfer_test_balanced_std": "transfer_ba_sd",
        "test_balanced_mean": "native_ba", "test_balanced_std": "native_ba_sd"}).reset_index()

    # Native BA of each WSI embedding, pooled over every source rotated into it.
    native = df[df["target"].isin(WSI_MODALITIES)].groupby(["target", "seed"])["test_balanced"].mean().groupby("target").agg(["mean", "std"])

    transfer = {(r["source"], r["target"]): (r["transfer_ba"], r["transfer_ba_sd"]) for _, r in pair.iterrows()}

    # Strip 1: WSI embeddings as source, rotated out into every modality.
    mat_out = pd.DataFrame(np.nan, index=WSI_MODALITIES, columns=ALL_MODALITIES)
    sd_out = pd.DataFrame(np.nan, index=WSI_MODALITIES, columns=ALL_MODALITIES)
    for src in WSI_MODALITIES:
        for tgt in ALL_MODALITIES:
            if src == tgt:
                mat_out.loc[src, tgt] = native.loc[src, "mean"]
                sd_out.loc[src, tgt] = native.loc[src, "std"]
            elif (src, tgt) in transfer:
                mat_out.loc[src, tgt] = transfer[(src, tgt)][0]
                sd_out.loc[src, tgt] = transfer[(src, tgt)][1]

    # Strip 2: WSI embeddings as target, rotated into from every modality (rows still WSI, so this is the transpose of the target-side slice).
    mat_in = pd.DataFrame(np.nan, index=WSI_MODALITIES, columns=ALL_MODALITIES)
    sd_in = pd.DataFrame(np.nan, index=WSI_MODALITIES, columns=ALL_MODALITIES)
    for tgt in WSI_MODALITIES:
        for src in ALL_MODALITIES:
            if src == tgt:
                mat_in.loc[tgt, src] = native.loc[tgt, "mean"]
                sd_in.loc[tgt, src] = native.loc[tgt, "std"]
            elif (src, tgt) in transfer:
                mat_in.loc[tgt, src] = transfer[(src, tgt)][0]
                sd_in.loc[tgt, src] = transfer[(src, tgt)][1]

    return mat_out, sd_out, mat_in, sd_in, pair, native


def plot_motif(mat_out, sd_out, mat_in, sd_in, labels, outfile):
    norm = shared_norm(mat_out, mat_in)
    panels = [(mat_out, sd_out, "Source (WSI)"), (mat_in, sd_in, "Target (WSI)")]
    return plot_heatmaps(panels, norm, labels, "Other Modality", outfile, xtick_rotation=45, xlabel_pad=1)


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat_out, sd_out, mat_in, sd_in, pair, native = build_tables(df, args.condition, args.isect_dim)

    print("Rotated out of WSI embedding (rows = source, cols = target):")
    print(mat_out.round(3).to_string())
    print("\nRotated into WSI embedding (rows = target, cols = source):")
    print(mat_in.round(3).to_string())
    print("\nNative BA of each WSI embedding (mean/sd over seeds):")
    print(native.round(4).to_string())

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    labels = omics_labels(args.isect_dim) | FIXED_LABELS
    plot_motif(mat_out, sd_out, mat_in, sd_in, labels, args.outfile)


if __name__ == "__main__":
    main()

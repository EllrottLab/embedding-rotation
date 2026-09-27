#!/usr/bin/env python3
#Full cross-modality BA matrix heatmap (raw BA): off-diagonal = transfer BA, diagonal = native BA.

import argparse

import numpy as np
import pandas as pd

from crossmod_heatmap import make_norm, plot_heatmaps
import crossmod_common as cc

MODALITY_ORDER = ["rna", "meth", "rppa", "bf37m", "bf50m", "bf93m", "bf127m", "bf147m", "gigapath", "gigapath_attn"]
LABELS = {
    "rna": "RNA", "meth": "Meth", "rppa": "RPPA",
    "bf37m": "BF-37M", "bf50m": "BF-50M", "bf93m": "BF-93M",
    "bf127m": "BF-127M", "bf147m": "BF-147M", "gigapath": "GigaPath", "gigapath_attn": "GigaPath-attn"}
FLEXIBLE_DIM_MODALITIES = {"rna", "meth", "rppa"}
GIGAPATH_FAMILY = {"gigapath", "gigapath_attn"}


def get_args():
    parser = argparse.ArgumentParser(description="Cross-modality BA matrix (RNA/Meth/RPPA/BulkFormer/GigaPath), expanding fig4a.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-d", "--isect-dim", type=int, default=256, help="Dim to use for RNA/Meth/RPPA pairs (default: 256).")
    parser.add_argument("-c", "--condition", default="procrustes_scale", help="Which condition column value to plot.")
    parser.add_argument("-o", "--outfile", default="./svgs/fig51_crossmod_matrix.svg", help="Output path for figure (None -> No Save).")
    return parser.parse_args()


def default_dim_rows(df):
    """Mask that drops fixed+flexible pairs whose flexible side is not at the closest-to-native isect dim (e.g. the 512-dim GigaPath runs made for fig54)."""
    keep = pd.Series(True, index=df.index)
    for flex, fixed, flex_dim in [("source", "target", "source_dim"), ("target", "source", "target_dim")]:
        mixed = df[flex].isin(FLEXIBLE_DIM_MODALITIES) & ~df[fixed].isin(FLEXIBLE_DIM_MODALITIES)
        expected = df[fixed].map(lambda m: cc.closest_isect_dim(cc.MODALITY_SPECS[m].get("dim") or 0))
        keep &= ~mixed | (df[flex_dim] == expected)
    return keep


def build_matrix(df, isect_dim, condition):
    df = df[df["condition"] == condition].copy()
    df = df[default_dim_rows(df)]
    both_flexible = df["source"].isin(FLEXIBLE_DIM_MODALITIES) & df["target"].isin(FLEXIBLE_DIM_MODALITIES)
    df = df[~both_flexible | (df["source_dim"] == isect_dim)]

    # Mean over tissues/folds within a seed first, so the SD reflects seed-to-seed variation.
    per_seed = df.groupby(["source", "target", "seed"])["transfer_test_balanced"].mean()
    agg = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    native = native_ba(df, isect_dim, condition, already_filtered=True)

    unknown = (set(agg.index.get_level_values(0)) | set(agg.index.get_level_values(1)) | set(native.index)) - set(MODALITY_ORDER)
    if unknown:
        raise ValueError(f"Modalities in results but not in MODALITY_ORDER/LABELS: {sorted(unknown)}")

    present = set(agg.index.get_level_values(0)) | set(agg.index.get_level_values(1)) | set(native.index)
    order = [m for m in MODALITY_ORDER if m in present]
    mat = pd.DataFrame(np.nan, index=order, columns=order)
    sd = pd.DataFrame(np.nan, index=order, columns=order)
    for (s, t), row in agg.iterrows():
        mat.loc[s, t] = row["mean"]
        sd.loc[s, t] = row["std"]
    for m in order:
        if m in native.index:
            mat.loc[m, m] = native.loc[m, "mean"]
            sd.loc[m, m] = native.loc[m, "std"]
    return mat, sd


def native_ba(df, isect_dim, condition, already_filtered=False):
    """Mean real-data BA per target modality, from unpadded pairs with non-GigaPath sources (GigaPath sources shrink the cohort)."""
    if not already_filtered:
        df = df[df["condition"] == condition]
    df = df[~df["padded"] & ~df["source"].isin(GIGAPATH_FAMILY)]
    df = df[~df["target"].isin(FLEXIBLE_DIM_MODALITIES) | (df["target_dim"] == isect_dim)]
    per_seed = df.groupby(["target", "seed"])["test_balanced"].mean()
    return per_seed.groupby("target").agg(["mean", "std"])


def plot_matrix(mat, sd, outfile):
    return plot_heatmaps([(mat, sd, "Source")], make_norm(mat), LABELS, "Target", outfile)


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat, sd = build_matrix(df, args.isect_dim, args.condition)
    plot_matrix(mat, sd, args.outfile)


if __name__ == "__main__":
    main()

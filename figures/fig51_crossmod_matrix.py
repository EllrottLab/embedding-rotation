#!/usr/bin/env python3
#Full cross-modality BA matrix heatmap (raw BA): off-diagonal = transfer BA, diagonal = native BA.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(".."))
from common import outfile_save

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


def build_matrix(df, isect_dim, condition):
    df = df[df["condition"] == condition].copy()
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
    order = list(mat.index)
    n = len(order)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=np.nanmin(mat.to_numpy()), vmax=np.nanmax(mat.to_numpy()))

    labels = [LABELS[m] for m in order]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("target")
    ax.set_ylabel("source")
    ax.set_title("Cross-modality BA (diagonal, bold: native BA of each modality)")

    vals = mat.to_numpy()
    mid = 0.5 * (np.nanmin(vals) + np.nanmax(vals))
    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            if not np.isnan(v):
                s = sd.to_numpy()[i, j]
                ax.text(j, i, f"{v:.3f}\n±{s:.3f}", ha="center", va="center", fontsize=5,
                        fontweight="bold" if i == j else "normal",
                        color="white" if v > mid else "black")

    fig.colorbar(im, ax=ax, label="mean balanced accuracy")
    fig.tight_layout()
    outfile_save(fig, outfile)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat, sd = build_matrix(df, args.isect_dim, args.condition)
    plot_matrix(mat, sd, args.outfile)


if __name__ == "__main__":
    main()

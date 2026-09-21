#!/usr/bin/env python3
#Full cross-modality delta-BA matrix heatmap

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
    parser = argparse.ArgumentParser(description="Cross-modality delta-BA matrix (RNA/Meth/RPPA/BulkFormer/GigaPath), expanding fig4a.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-d", "--isect-dim", type=int, default=256, help="Dim to use for RNA/Meth/RPPA pairs (default: 256).")
    parser.add_argument("-c", "--condition", default="procrustes_scale", help="Which condition column value to plot.")
    parser.add_argument("-o", "--outfile", default="./svgs/fig51_crossmod_matrix.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("--native-diagonal", action="store_true", help="Show each modality's native (real-data) BA in bold on the diagonal; adds '_nativeba' to the output filename.")
    return parser.parse_args()


def build_matrix(df, isect_dim, condition):
    df = df[df["condition"] == condition].copy()
    both_flexible = df["source"].isin(FLEXIBLE_DIM_MODALITIES) & df["target"].isin(FLEXIBLE_DIM_MODALITIES)
    df = df[~both_flexible | (df["source_dim"] == isect_dim)]

    df["delta_ba"] = df["transfer_test_balanced"] - df["test_balanced"]
    agg = df.groupby(["source", "target"])["delta_ba"].mean()

    unknown = (set(agg.index.get_level_values(0)) | set(agg.index.get_level_values(1))) - set(MODALITY_ORDER)
    if unknown:
        raise ValueError(f"Modalities in results but not in MODALITY_ORDER/LABELS: {sorted(unknown)}")

    present = set(agg.index.get_level_values(0)) | set(agg.index.get_level_values(1))
    order = [m for m in MODALITY_ORDER if m in present]
    mat = pd.DataFrame(np.nan, index=order, columns=order)
    for (s, t), v in agg.items():
        mat.loc[s, t] = v
    return mat


def native_ba(df, isect_dim, condition):
    """Mean real-data BA per target modality, from unpadded pairs with non-GigaPath sources (GigaPath sources shrink the cohort)."""
    df = df[(df["condition"] == condition) & ~df["padded"] & ~df["source"].isin(GIGAPATH_FAMILY)]
    df = df[~df["target"].isin(FLEXIBLE_DIM_MODALITIES) | (df["target_dim"] == isect_dim)]
    return df.groupby("target")["test_balanced"].mean()


def plot_matrix(mat, outfile, native=None):
    order = list(mat.index)
    n = len(order)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    vmin = min(np.nanmin(mat.to_numpy()), 0)
    im = ax.imshow(mat.to_numpy(), cmap="Blues_r", vmin=vmin, vmax=0)

    labels = [LABELS[m] for m in order]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("target")
    ax.set_ylabel("source")
    title = "Cross-modality ΔBA (transfer BA - real BA)"
    if native is not None:
        title += "\nDiagonal (bold): native BA of each modality"
    ax.set_title(title)

    for i in range(n):
        for j in range(n):
            v = mat.to_numpy()[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)

    if native is not None:
        for i, m in enumerate(order):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="#e6e6e6", edgecolor="none"))
            ax.text(i, i, f"{native[m]:.2f}", ha="center", va="center", fontsize=6.5, fontweight="bold")

    fig.colorbar(im, ax=ax, label="mean ΔBA")
    fig.tight_layout()
    outfile_save(fig, outfile)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat = build_matrix(df, args.isect_dim, args.condition)
    outfile = args.outfile
    native = None
    if args.native_diagonal:
        native = native_ba(df, args.isect_dim, args.condition)
        if outfile:
            root, ext = os.path.splitext(outfile)
            outfile = f"{root}_nativeba{ext}"
    plot_matrix(mat, outfile, native)


if __name__ == "__main__":
    main()

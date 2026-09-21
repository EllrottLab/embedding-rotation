#!/usr/bin/env python3
"""Full cross-modality delta-BA matrix heatmap, expanding fig4a to BulkFormer/GigaPath."""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(".."))
from common import outfile_save

MODALITY_ORDER = ["rna", "meth", "rppa", "bf37m", "bf50m", "bf93m", "bf127m", "bf147m", "gigapath"]
LABELS = {
    "rna": "RNA", "meth": "Meth", "rppa": "RPPA",
    "bf37m": "BF-37M", "bf50m": "BF-50M", "bf93m": "BF-93M",
    "bf127m": "BF-127M", "bf147m": "BF-147M", "gigapath": "GigaPath"}
FLEXIBLE_DIM_MODALITIES = {"rna", "meth", "rppa"}


def get_args():
    parser = argparse.ArgumentParser(description="Cross-modality delta-BA matrix (RNA/Meth/RPPA/BulkFormer/GigaPath), expanding fig4a.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-d", "--isect-dim", type=int, default=256, help="Dim to use for RNA/Meth/RPPA pairs (default: 256).")
    parser.add_argument("-c", "--condition", default="procrustes_scale", help="Which condition column value to plot.")
    parser.add_argument("-o", "--outfile", default="./svgs/fig51_crossmod_matrix.svg", help="Output path for figure (None -> No Save).")
    return parser.parse_args()


def build_matrix(df, isect_dim, condition):
    df = df[df["condition"] == condition].copy()
    both_flexible = df["source"].isin(FLEXIBLE_DIM_MODALITIES) & df["target"].isin(FLEXIBLE_DIM_MODALITIES)
    df = df[~both_flexible | (df["source_dim"] == isect_dim)]

    df["delta_ba"] = df["transfer_test_balanced"] - df["test_balanced"]
    agg = df.groupby(["source", "target"])["delta_ba"].mean()

    mat = pd.DataFrame(np.nan, index=MODALITY_ORDER, columns=MODALITY_ORDER)
    for (s, t), v in agg.items():
        mat.loc[s, t] = v
    return mat


def plot_matrix(mat, outfile):
    n = len(MODALITY_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    vmin = min(np.nanmin(mat.to_numpy()), 0)
    im = ax.imshow(mat.to_numpy(), cmap="Blues_r", vmin=vmin, vmax=0)

    labels = [LABELS[m] for m in MODALITY_ORDER]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("target")
    ax.set_ylabel("source")
    ax.set_title("Cross-modality ΔBA (transfer BA - real BA)")

    for i in range(n):
        for j in range(n):
            v = mat.to_numpy()[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)

    fig.colorbar(im, ax=ax, label="mean ΔBA")
    fig.tight_layout()
    outfile_save(fig, outfile)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat = build_matrix(df, args.isect_dim, args.condition)
    plot_matrix(mat, args.outfile)


if __name__ == "__main__":
    main()

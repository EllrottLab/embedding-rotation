#!/usr/bin/env python3
#GigaPath vs GigaPath-attn motif: two 2x6 strips (WSI embedding as source / as target) instead of the full 6x6 matrix, since the RNA/Meth/RPPA/BF-93M corner is already covered by fig53.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(".."))
from common import outfile_save

ALL_MODALITIES = ["rna", "meth", "rppa", "bf93m", "gigapath", "gigapath_attn"]
WSI_MODALITIES = ["gigapath", "gigapath_attn"]
LABELS = {"rna": "RNA", "meth": "Meth", "rppa": "RPPA", "bf93m": "BF-93M", "gigapath": "GigaPath", "gigapath_attn": "GigaPath-attn"}


def get_args():
    parser = argparse.ArgumentParser(description="GigaPath/GigaPath-attn cross-modality BA motif: transfer BA in/out of the two WSI embeddings only.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which condition column value to use.")
    parser.add_argument("-o", "--outfile", default="./svgs/fig54_crossmod_matrix_gigapath_motif.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", default="./tables/fig54_crossmod_matrix_gigapath_motif.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def build_tables(df, condition):
    df = df[(df["condition"] == condition) & df["source"].isin(ALL_MODALITIES) & df["target"].isin(ALL_MODALITIES)].copy()
    df = df[df["source"].isin(WSI_MODALITIES) | df["target"].isin(WSI_MODALITIES)]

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


def _draw_strip(ax, mat, sd, vmin, vmax, ylabel):
    n_rows, n_cols = mat.shape
    im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([LABELS[m] for m in mat.index])
    ax.set_ylabel(ylabel)
    mid = 0.5 * (vmin + vmax)
    for i in range(n_rows):
        for j in range(n_cols):
            v = mat.to_numpy()[i, j]
            if not np.isnan(v):
                s = sd.to_numpy()[i, j]
                on_diag = mat.index[i] == mat.columns[j]
                ax.text(j, i, f"{v:.3f}\n±{s:.3f}", ha="center", va="center", fontsize=7.5,
                        fontweight="bold" if on_diag else "normal",
                        color="white" if v > mid + 0.02 else "black")
    return im


def plot_motif(mat_out, sd_out, mat_in, sd_in, outfile):
    vmin = min(np.nanmin(mat_out.to_numpy()), np.nanmin(mat_in.to_numpy()))
    vmax = max(np.nanmax(mat_out.to_numpy()), np.nanmax(mat_in.to_numpy()))

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True)

    _draw_strip(axes[0], mat_out, sd_out, vmin, vmax, "source (WSI)")
    axes[0].set_title("Rotated out of the WSI embedding")

    im = _draw_strip(axes[1], mat_in, sd_in, vmin, vmax, "target (WSI)")
    axes[1].set_title("Rotated into the WSI embedding")
    axes[1].set_xticks(range(len(ALL_MODALITIES)))
    axes[1].set_xticklabels([LABELS[m] for m in ALL_MODALITIES], rotation=45, ha="right")
    axes[1].set_xlabel("other modality")

    fig.suptitle("GigaPath vs GigaPath-attn cross-modality BA")
    fig.colorbar(im, ax=axes, label="mean balanced accuracy", fraction=0.046, pad=0.02)
    outfile_save(fig, outfile)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat_out, sd_out, mat_in, sd_in, pair, native = build_tables(df, args.condition)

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

    plot_motif(mat_out, sd_out, mat_in, sd_in, args.outfile)


if __name__ == "__main__":
    main()

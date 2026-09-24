#!/usr/bin/env python3
#RNA/Meth/RPPA/BF-93M cross-modality BA matrix at the shared 512-dim (raw BA, not delta). Off-diagonal = transfer BA after rotating source into target, diagonal = native BA of the target embedding.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(".."))
from common import outfile_save

MODALITY_ORDER = ["rna", "meth", "rppa", "bf93m"]
LABELS = {"rna": "RNA", "meth": "Meth", "rppa": "RPPA", "bf93m": "BF-93M"}


def get_args():
    parser = argparse.ArgumentParser(description="RNA/Meth/RPPA/BF-93M cross-modality BA matrix at 512-dim, with native BA on the diagonal.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which condition column value to use.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", default="./svgs/fig53_crossmod_matrix_omics_ba.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", default="./tables/fig53_crossmod_matrix_omics_ba.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def build_tables(df, condition, isect_dim):
    df = df[(df["condition"] == condition) & df["source"].isin(MODALITY_ORDER) & df["target"].isin(MODALITY_ORDER)].copy()
    df = df[(df["source_dim"] == isect_dim) & (df["target_dim"] == isect_dim)]
    df["delta_ba"] = df["transfer_test_balanced"] - df["test_balanced"]

    # Mean over tissues/folds within a seed first, so the SD reflects seed-to-seed variation.
    per_seed = df.groupby(["source", "target", "seed"])[["transfer_test_balanced", "test_balanced", "delta_ba"]].mean()
    pair = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    pair.columns = [f"{m}_{s}" for m, s in pair.columns]
    pair = pair.rename(columns={
        "transfer_test_balanced_mean": "transfer_ba", "transfer_test_balanced_std": "transfer_ba_sd",
        "test_balanced_mean": "native_ba", "test_balanced_std": "native_ba_sd",
        "delta_ba_mean": "delta_ba", "delta_ba_std": "delta_ba_sd"}).reset_index()

    # Native BA depends only on the target, pooled over every source pairing.
    native = df.groupby(["target", "seed"])["test_balanced"].mean().groupby("target").agg(["mean", "std"])

    mat = pd.DataFrame(np.nan, index=MODALITY_ORDER, columns=MODALITY_ORDER)
    sd = pd.DataFrame(np.nan, index=MODALITY_ORDER, columns=MODALITY_ORDER)
    for _, r in pair.iterrows():
        mat.loc[r["source"], r["target"]] = r["transfer_ba"]
        sd.loc[r["source"], r["target"]] = r["transfer_ba_sd"]
    for t in MODALITY_ORDER:
        mat.loc[t, t] = native.loc[t, "mean"]
        sd.loc[t, t] = native.loc[t, "std"]
    return mat, sd, pair, native


def plot_matrix(mat, sd, outfile):
    n = len(MODALITY_ORDER)
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=np.nanmin(mat.to_numpy()), vmax=np.nanmax(mat.to_numpy()))

    labels = [LABELS[m] for m in MODALITY_ORDER]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("target")
    ax.set_ylabel("source")
    ax.set_title("RNA/Meth/RPPA/BF-93M cross-model BA (diagonal = native BA)")

    for i in range(n):
        for j in range(n):
            v = mat.to_numpy()[i, j]
            if not np.isnan(v):
                s = sd.to_numpy()[i, j]
                ax.text(j, i, f"{v:.3f}\n±{s:.3f}", ha="center", va="center", fontsize=7,
                        fontweight="bold" if i == j else "normal",
                        color="white" if v > 0.5 * (np.nanmin(mat.to_numpy()) + np.nanmax(mat.to_numpy())) + 0.02 else "black")

    fig.colorbar(im, ax=ax, label="mean balanced accuracy")
    fig.tight_layout()
    outfile_save(fig, outfile)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat, sd, pair, native = build_tables(df, args.condition, args.isect_dim)

    print("BA matrix (rows = source, cols = target, diagonal = native BA):")
    print(mat.round(3).to_string())
    print("\nNative BA per target (mean/sd over seeds):")
    print(native.round(4).to_string())

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    plot_matrix(mat, sd, args.outfile)


if __name__ == "__main__":
    main()

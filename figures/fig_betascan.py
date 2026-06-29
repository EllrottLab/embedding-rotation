#!/usr/bin/env python

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
sys.path.append(os.path.abspath(".."))
from notebooks.common import json_to_df

def get_args():
    parser = argparse.ArgumentParser(description="Beta scan figure: subtype recognition and RMSD vs beta regularization parameter.")
    parser.add_argument("-r", "--results-dir", type=str, default="../results_betascan", help="Directory containing betascan JSON and TSV files.")
    parser.add_argument("-o", "--outfile", type=str, default=None, help="Path to save the figure (default: <results-dir>/fig_betascan.svg).")
    return parser.parse_args()

def betascan_plot_prep(results_dir):
    """
    Returns (combined, means) DataFrames keyed by beta string, sorted by float value.
    """
    json_files = glob.glob(os.path.join(results_dir, "betascan_nodecode.*.json"))
    betas = sorted(
        [os.path.basename(f).removeprefix("betascan_nodecode.").removesuffix(".json") for f in json_files],
        key=float
    )

    dfs = {}
    for b in betas:
        df = json_to_df(os.path.join(results_dir, f"betascan_nodecode.{b}.json"))
        agg = df.groupby("seed")[["transfer_test_balanced", "test_balanced"]].mean()
        rmsd_df = pd.read_csv(os.path.join(results_dir, f"betascan_rmsd.{b}.tsv"), sep="\t")
        rmsd_df["seed"] = rmsd_df["seed"].str.replace(r'^gene_split_', '', regex=True)
        rmsd_cols = [col for col in rmsd_df.columns if col.startswith('rmsd_')]
        rmsd_series = rmsd_df.groupby('seed')[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean()))
        dfs[b] = agg.join(rmsd_series)

    combined = pd.concat(dfs, names=["beta", "seed"]).reset_index(level="beta")
    means = combined.groupby("beta")[["transfer_test_balanced", "test_balanced"]].mean()
    means = means.loc[betas]
    return combined, means

def plot_betascan(
    combined,
    means,
    outfile=None,
    color_a="#1f77b4",
    color_b="red",
    color_ref="black"):

    betas = means.index.tolist()
    x_pos = list(range(len(betas)))
    pos_map = {b: i for i, b in enumerate(betas)}
    seeds = combined.index.unique()
    fig, (ax_ba, ax_rmsd) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"hspace": 0})

    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("beta")
        x = [pos_map[b] for b in betas if b in seed_data.index]

        y = [seed_data.loc[b, "test_balanced"] for b in betas if b in seed_data.index]
        ax_ba.plot(x, y, color=color_ref, alpha=0.15, linewidth=0.8, linestyle="--")
        ax_ba.scatter(x, y, color=color_ref, alpha=0.2, marker="D", s=20)

        y_transfer = [seed_data.loc[b, "transfer_test_balanced"] for b in betas if b in seed_data.index]
        ax_ba.plot(x, y_transfer, color=color_a, alpha=0.15, linewidth=0.8)
        ax_ba.scatter(x, y_transfer, color=color_a, alpha=0.2, marker="D", s=20)

    mean_y = means.loc[betas, "test_balanced"].values
    ax_ba.plot(x_pos, mean_y, color=color_ref, linewidth=2.5, linestyle="--", zorder=5)
    ax_ba.scatter(x_pos, mean_y, color=color_ref, s=70, marker="D", zorder=6, label="Set2 Embedded BA")

    mean_y_transfer = means.loc[betas, "transfer_test_balanced"].values
    ax_ba.plot(x_pos, mean_y_transfer, color=color_a, linewidth=2.5, zorder=5)
    ax_ba.scatter(x_pos, mean_y_transfer, color=color_a, s=70, marker="D", zorder=6, label="Set1 Transform BA (No Decode)")

    ax_ba.set_ylabel("Subtype Recognition (BA)", fontsize=14)
    ax_ba.tick_params(axis="y", labelsize=12)
    ax_ba.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_ba.grid(axis="y", color="lightgrey", alpha=0.5)
    plt.setp(ax_ba.get_xticklabels(), visible=False)

    rmsd_col = "rmsd_2emb_1embrot"
    rmsd_ref_col = "rmsd_2raw_2embdec"

    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("beta")
        x = [pos_map[b] for b in betas if b in seed_data.index]
        y = [seed_data.loc[b, rmsd_col] for b in betas if b in seed_data.index]
        ax_rmsd.plot(x, y, color=color_b, alpha=0.15, linewidth=0.8)
        ax_rmsd.scatter(x, y, color=color_b, alpha=0.2, marker="o", s=20)

        y_ref = [seed_data.loc[b, rmsd_ref_col] for b in betas if b in seed_data.index]
        ax_rmsd.plot(x, y_ref, color=color_ref, alpha=0.15, linewidth=0.8, linestyle="--")
        ax_rmsd.scatter(x, y_ref, color=color_ref, alpha=0.2, marker="o", s=20)

    rmsd_means = combined.groupby("beta")[[rmsd_col, rmsd_ref_col]].mean().loc[betas]
    mean_y_ref = rmsd_means[rmsd_ref_col].values
    ax_rmsd.plot(x_pos, mean_y_ref, color=color_ref, linewidth=2.5, linestyle="--", zorder=5)
    ax_rmsd.scatter(x_pos, mean_y_ref, color=color_ref, s=70, marker="o", zorder=6,
                    label="Set2 Reconstruction RMSD")

    mean_y = rmsd_means[rmsd_col].values
    ax_rmsd.plot(x_pos, mean_y, color=color_b, linewidth=2.5, zorder=5)
    ax_rmsd.scatter(x_pos, mean_y, color=color_b, s=70, marker="o", zorder=6,
                    label="Set1 Transform RMSD (No Decode)")

    ax_rmsd.set_xticks(x_pos)
    ax_rmsd.set_xticklabels(betas, fontsize=12)
    ax_rmsd.set_xlabel("β (Beta)", fontsize=14)
    ax_rmsd.set_ylabel("RMSD", fontsize=14)
    ax_rmsd.tick_params(axis="y", labelsize=12)
    ax_rmsd.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_rmsd.grid(axis="y", color="lightgrey", alpha=0.5)

    handles, labels = [], []
    for ax in (ax_ba, ax_rmsd):
        h, l = ax.get_legend_handles_labels()
        handles += h
        labels += l
    fig.legend(handles, labels, fontsize=10, loc="lower center",
               bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False)

    if outfile is not None:
        fig.savefig(outfile, dpi=300, bbox_inches="tight")
        print(f"Saved betascan figure to {outfile}")

    return fig

def main():
    args = get_args()
    combined, means = betascan_plot_prep(args.results_dir)
    outfile = args.outfile or os.path.join(args.results_dir, "fig_betascan.svg")
    plot_betascan(combined, means, outfile=outfile)

if __name__ == "__main__":
    main()

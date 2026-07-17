#!/usr/bin/env python

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
sys.path.append(os.path.abspath(".."))
from common import json_to_df

def get_args():
    parser = argparse.ArgumentParser(description="Beta scan figure: subtype recognition and RMSD vs beta regularization parameter.")
    parser.add_argument("-r", "--results-dir", type=str, default="../results/beta_scan", help="Directory containing betascan JSON and TSV files.")
    parser.add_argument("-m", "--mu-path", type=str, default="../models/betascan/gene_split_42.set1.{beta}.{dim}.model.latent_mu.tsv", help="Path template for latent mu TSV files (default: ../models/betascan/gene_split_42.set1.{beta}.{dim}.model.latent_mu.tsv).")
    parser.add_argument("-o", "--outfile", type=str, default=None, help="Path to save the figure (default: <results-dir>/fig_betascan.svg).")
    return parser.parse_args()

def calc_active_units(dim=512, # Potential feature added after og betascan, only reason outside of the main betascan_plot_prep() functiom/loop
    betas = ["0", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1", "1"],
    mu_path="../models/betascan/gene_split_42.set1.{beta}.{dim}.model.latent_mu.tsv",
    var_thresh=1e-2):
    '''Calculates the percentage of active units (variance of mu > var_thresh) for each beta.'''
    records = []
    for beta in betas:
        if type(beta) is not str:
            raise ValueError("Due to Nextflow / Python Scientific Notation Discrepancy, beta values must be passed as strings. For example, use '1e-5' instead of 1e-5. (Nextflow: 1e-5, Python: 1e-05)")

        mu_df = pd.read_csv(mu_path.format(dim=dim, beta=str(beta)), sep="\t", index_col=0)
        n_active = (((mu_df.var(axis=0) > var_thresh).sum()) / dim)
        records.append({"beta": beta, "units_active": n_active})

    return pd.DataFrame(records, index=None).set_index("beta")

def betascan_plot_prep(results_dir, mu_path = "../models/betascan/gene_split_42.set1.{beta}.{dim}.model.latent_mu.tsv"):
    """
    Returns (combined, means) DataFrames keyed by beta string, sorted by float value.
    """
    json_files = glob.glob(os.path.join(results_dir, "betascan_nodecode.*.json"))
    betas = sorted([os.path.basename(f).removeprefix("betascan_nodecode.").removesuffix(".json") for f in json_files], key=float)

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

    active = calc_active_units(dim=512, betas=betas, mu_path=mu_path, var_thresh=1e-2) 
    means = pd.merge(means, active, left_index=True, right_index=True)
    return combined, means

def plot_betascan(
    combined,
    means,
    outfile=None,
    color_a="#d62728",
    color_b="#1f77b4",
    color_c="#FFB200"):

    '''Dual-axis alignment error vs. subtype recognition plot (styled like fig21_rmsd_recognition_by_dim.py's
    2.1 figure), with reconstruction error kept in its own panel since it is measured in a different space
    (raw features) than the alignment error (latent embeddings) and isn't directly comparable on one axis.'''

    betas = means.index.tolist()
    x_pos = list(range(len(betas)))
    pos_map = {b: i for i, b in enumerate(betas)}
    seeds = combined.index.unique()
    rmsd_means = combined.groupby("beta")[["rmsd_2emb_1embrot", "rmsd_2raw_2embdec"]].mean().loc[betas]

    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"hspace": 0})
    ax2 = ax1.twinx()
    ax4 = ax3.twinx()
    ax1.grid(axis="y", color="lightgrey", alpha=0.5, zorder=1)

    trans_ba = blended_transform_factory(ax1.transData, ax2.transData)
    ba_values = pd.concat([combined["transfer_test_balanced"], combined["test_balanced"]])
    ba_margin = (ba_values.max() - ba_values.min()) * 0.05
    ax2.set_ylim(ba_values.min() - ba_margin, ba_values.max() + ba_margin)

    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("beta")
        x = [pos_map[b] for b in betas if b in seed_data.index]

        y_align = [seed_data.loc[b, "rmsd_2emb_1embrot"] for b in betas if b in seed_data.index]
        ax1.plot(x, y_align, color=color_a, alpha=0.1, linewidth=0.8, zorder=1)
        ax1.scatter(x, y_align, color=color_a, alpha=0.15, marker="o", s=20, zorder=1)

        y_ba = [seed_data.loc[b, "transfer_test_balanced"] for b in betas if b in seed_data.index]
        ax1.plot(x, y_ba, color=color_b, alpha=0.1, linewidth=0.8, transform=trans_ba, zorder=1)
        ax1.scatter(x, y_ba, color=color_b, alpha=0.15, marker="D", s=20, transform=trans_ba, zorder=1)

        y_ba_ref = [seed_data.loc[b, "test_balanced"] for b in betas if b in seed_data.index]
        ax1.plot(x, y_ba_ref, color=color_b, alpha=0.1, linewidth=0.8, linestyle="--", transform=trans_ba, zorder=1)
        ax1.scatter(x, y_ba_ref, color=color_b, alpha=0.15, marker="D", s=20, transform=trans_ba, zorder=1)

    ax1.plot(x_pos, means.loc[betas, "test_balanced"], color=color_b, linewidth=2.5, linestyle="--",
             marker="D", markersize=8, transform=trans_ba, zorder=4, label="Set2 Embedded BA")
    ax1.scatter(x_pos, means.loc[betas, "test_balanced"], color=color_b, s=70, marker="D", transform=trans_ba, zorder=4)

    ax1.plot(x_pos, means.loc[betas, "transfer_test_balanced"], color=color_b, linewidth=2.5,
             marker="D", markersize=8, transform=trans_ba, zorder=5, label="Mean BA (Transfer Test)")
    ax1.scatter(x_pos, means.loc[betas, "transfer_test_balanced"], color=color_b, s=70, marker="D", transform=trans_ba, zorder=5)

    ax1.plot(x_pos, rmsd_means["rmsd_2emb_1embrot"], color=color_a, linewidth=2.5,
             marker="o", markersize=8, zorder=6, label="Mean RMSD (Emb vs Emb-Rot)")
    ax1.scatter(x_pos, rmsd_means["rmsd_2emb_1embrot"], color=color_a, s=70, marker="o", zorder=6)

    ax1.set_ylabel("Alignment Error (RMSD)", color=color_a, labelpad=10, fontsize=14)
    ax2.set_ylabel("Subtype Recognition (Mean BA)", color=color_b, labelpad=10, fontsize=14)
    ax1.yaxis.set_major_locator(MultipleLocator(0.05))
    ax2.yaxis.set_major_locator(MultipleLocator(0.05))
    ax1.tick_params(axis="y", labelcolor=color_a, labelsize=12)
    ax2.tick_params(axis="y", labelcolor=color_b, labelsize=12)
    ax1.set_xticks(x_pos)
    plt.setp(ax1.get_xticklabels(), visible=False)

    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("beta")
        x = [pos_map[b] for b in betas if b in seed_data.index]
        y_recon = [seed_data.loc[b, "rmsd_2raw_2embdec"] for b in betas if b in seed_data.index]
        ax3.plot(x, y_recon, color="black", alpha=0.1, linewidth=0.8, zorder=3)
        ax3.scatter(x, y_recon, color="black", alpha=0.15, marker="o", s=20, zorder=3)

    ax3.plot(x_pos, rmsd_means["rmsd_2raw_2embdec"], color="black", linewidth=2.5,
             marker="o", markersize=8, zorder=5, label="Mean RMSD (Raw vs Emb-Dec)")
    ax3.scatter(x_pos, rmsd_means["rmsd_2raw_2embdec"], color="black", s=70, marker="o", zorder=5)

    ax3.plot(x_pos, means.loc[betas, "units_active"], color=color_c, linewidth=2.5,
             marker="s", markersize=8, zorder=6, label="Proportion of Active Units (Var(μ) > 1e-2)")
    ax3.scatter(x_pos, means.loc[betas, "units_active"], color=color_c, s=70, marker="s", zorder=6)

    ax4.set_ylim(-0.05, 1.05)

    ax3.set_ylabel("Reconstruction Error (RMSD)", labelpad=10, fontsize=14)
    ax4.set_ylabel("Proportion of Active Units", color=color_c, labelpad=10, fontsize=14)
    ax3.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax4.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax3.tick_params(axis="y", labelsize=12)
    ax4.tick_params(axis="y", labelcolor=color_c, labelsize=12)
    ax3.grid(axis="y", color="lightgrey", alpha=0.5)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(betas, fontsize=12)
    ax3.set_xlabel("β (Beta)", fontsize=14)

    h1, l1 = ax1.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    fig.legend(h1 + h3, l1 + l3, fontsize=10, loc="lower center",
               bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, handlelength=4)
    fig.subplots_adjust(right=0.85)

    if outfile is not None:
        fig.savefig(outfile, dpi=300, bbox_inches="tight")
        print(f"Saved betascan figure to {outfile}")

    return fig

def main():
    args = get_args()
    combined, means = betascan_plot_prep(args.results_dir, args.mu_path)
    outfile = args.outfile or os.path.join(args.results_dir, "fig_betascan.svg")
    plot_betascan(combined, means, outfile=outfile)

if __name__ == "__main__":
    main()

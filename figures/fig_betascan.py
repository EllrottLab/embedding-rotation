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
from common import json_to_df, pad_canvas_for_legend, get_plot_options, set_ylabel_margin, fmt_num, print_header, print_table, outfile_save

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from gene_split_betascan.py, formats data, and creates betascan performance plot.")
    parser.add_argument("-r", "--results-dir", type=str, default="../results/beta_scan", help="Directory containing betascan JSON and TSV files.")
    parser.add_argument("-m", "--mu-path", type=str, default="../models/betascan/TCGA-SETA-RNA-VAE-{dim}-{seed}-B{beta}.model.latent_mu.tsv", help="Path template for latent mu TSV files (default: ../models/betascan/TCGA-SETA-RNA-VAE-{dim}-{seed}-B{beta}.model.latent_mu.tsv).")
    parser.add_argument("-o", "--outfile", type=str, default=None, help="Path to save the figure (default: ../figures/svgs/fig_betascan.svg).")
    parser.add_argument("--savestats", action="store_true", help="Save the betascan summary table as TSV to ../benchmarking_stats (flag).")
    return parser.parse_args()

def calc_active_units(dim=512, # Potential feature added after og betascan, only reason outside of the main betascan_plot_prep() functiom/loop
    betas = ["0", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1", "1"],
    seeds = ["42", "123", "456", "789", "101112"],
    mu_path="../models/betascan/TCGA-SETA-RNA-VAE-{dim}-{seed}-B{beta}.model.latent_mu.tsv",
    var_thresh=1e-2):
    '''Calculates the mean percentage of active units (variance of mu > var_thresh) for each beta, averaged across the genesplit seeds.
    Set1 only: set2's encoder health is already tracked via the reconstruction RMSD panel (recon_rmsd_target), so this isolates set1 (VAE1) posterior collapse, which has no other proxy in the figure.'''
    records = []
    for beta in betas:
        if type(beta) is not str:
            raise ValueError("Due to Nextflow / Python Scientific Notation Discrepancy, beta values must be passed as strings. For example, use '1e-5' instead of 1e-5. (Nextflow: 1e-5, Python: 1e-05)")

        seed_fracs = []
        for seed in seeds:
            mu_df = pd.read_csv(mu_path.format(dim=dim, beta=str(beta), seed=seed), sep="\t", index_col=0)
            seed_fracs.append(((mu_df.var(axis=0) > var_thresh).sum()) / dim)
        records.append({"beta": beta, "units_active": np.mean(seed_fracs), "units_active_std": np.std(seed_fracs, ddof=1)})

    return pd.DataFrame(records, index=None).set_index("beta")

def betascan_plot_prep(results_dir, mu_path = "../models/betascan/TCGA-SETA-RNA-VAE-{dim}-{seed}-B{beta}.model.latent_mu.tsv"):
    """ Prepares combined and means DataFrames keyed by beta string, sorted by float value for betascan performance plots."""
    json_files = glob.glob(os.path.join(results_dir, "betascan_nodecode.*.json"))
    betas = sorted([os.path.basename(f).removeprefix("betascan_nodecode.").removesuffix(".json") for f in json_files], key=float)

    dfs = {}
    for b in betas:
        df = json_to_df(os.path.join(results_dir, f"betascan_nodecode.{b}.json"))
        agg = df.groupby("seed")[["transfer_test_ba", "test_ba"]].mean()
        rmsd_df = pd.read_csv(os.path.join(results_dir, f"betascan_rmsd.{b}.tsv"), sep="\t", dtype={"seed": str}) # Bare seeds ("42"), matching json_to_df
        rmsd_cols = [col for col in rmsd_df.columns if "rmsd" in col]
        rmsd_series = rmsd_df.groupby('seed')[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean()))
        dfs[b] = agg.join(rmsd_series)

    combined = pd.concat(dfs, names=["beta", "seed"]).reset_index(level="beta")
    means = combined.groupby("beta")[["transfer_test_ba", "test_ba"]].mean()
    means = means.loc[betas]

    seeds = combined.index.unique().tolist()
    active = calc_active_units(dim=512, betas=betas, seeds=seeds, mu_path=mu_path, var_thresh=1e-2)
    means = pd.merge(means, active, left_index=True, right_index=True)
    return combined, means

def plot_betascan(
    combined,
    means,
    outfile=None,
    color_a="#d62728",
    color_b="#1f77b4",
    color_c="#FFB200",
    savestats=False):
    '''Betascan performance plot. Note reconstruction error is kept in its own panel as it is measured in a different space (raw features) than the alignment error (latent embeddings) and isn't directly comparable.'''

    opts = get_plot_options()
    PLOT_W, PLOT_H = opts["halfwidth"], 3.0
    MARGIN = opts["ylabel_margin"]
    BASE_W, BASE_H = MARGIN + PLOT_W + MARGIN, PLOT_H

    betas = means.index.tolist()
    x_pos = list(range(len(betas)))
    pos_map = {b: i for i, b in enumerate(betas)}
    seeds = combined.index.unique()

    rmsd_means = combined.groupby("beta")[["alignment_rmsd", "recon_rmsd_target"]].mean().loc[betas]
    rmsd_stds = combined.groupby("beta")[["alignment_rmsd", "recon_rmsd_target"]].std().loc[betas]  # Across the 5 genesplit seeds (independent VAE retrains)
    ba_stds = combined.groupby("beta")[["transfer_test_ba", "test_ba"]].std().loc[betas]

    print_header("fig_betascan  β sweep", unit="genesplit seed", n=len(seeds), spread="SD")
    print_table(["β", "AlnErr", "SD", "RecErr", "SD", "TransferBA", "SD", "CeilingBA", "SD", "ActiveUnits", "SD"],
                [[b,
                  fmt_num(rmsd_means.loc[b, "alignment_rmsd"]), fmt_num(rmsd_stds.loc[b, "alignment_rmsd"]),
                  fmt_num(rmsd_means.loc[b, "recon_rmsd_target"]), fmt_num(rmsd_stds.loc[b, "recon_rmsd_target"]),
                  fmt_num(means.loc[b, "transfer_test_ba"]), fmt_num(ba_stds.loc[b, "transfer_test_ba"]),
                  fmt_num(means.loc[b, "test_ba"]), fmt_num(ba_stds.loc[b, "test_ba"]),
                  fmt_num(means.loc[b, "units_active"]), fmt_num(means.loc[b, "units_active_std"])] for b in betas])

    if savestats:
        os.makedirs("../benchmarking_stats", exist_ok=True)
        table = pd.DataFrame({
            "beta": betas,
            "alignment_rmsd_mean": rmsd_means.loc[betas, "alignment_rmsd"].values,
            "alignment_rmsd_std": rmsd_stds.loc[betas, "alignment_rmsd"].values,
            "recon_rmsd_target_mean": rmsd_means.loc[betas, "recon_rmsd_target"].values,
            "recon_rmsd_target_std": rmsd_stds.loc[betas, "recon_rmsd_target"].values,
            "transfer_ba_mean": means.loc[betas, "transfer_test_ba"].values,
            "transfer_ba_std": ba_stds.loc[betas, "transfer_test_ba"].values,
            "ceiling_ba_mean": means.loc[betas, "test_ba"].values,
            "ceiling_ba_std": ba_stds.loc[betas, "test_ba"].values,
            "active_units_mean": means.loc[betas, "units_active"].values,
            "active_units_std": means.loc[betas, "units_active_std"].values})
        table.to_csv("../benchmarking_stats/fig_betascan_summary.tsv", sep="\t", index=False)
        print("Saved ../benchmarking_stats/fig_betascan_summary.tsv")

    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(BASE_W, BASE_H), sharex=True, gridspec_kw={"hspace": 0})
    ax2 = ax1.twinx()
    ax4 = ax3.twinx()
    ax1.grid(axis="y", color="lightgrey", alpha=0.5, zorder=1)
    trans_ba = blended_transform_factory(ax1.transData, ax2.transData)
    ba_ylim = (0.39, 0.81)  # 0.01 padding on both ends so the 0.40/0.80 tick labels stay within the panel
    ax2.set_ylim(*ba_ylim)
    ba_bottom_frac = (0.40 - ba_ylim[0]) / (ba_ylim[1] - ba_ylim[0])  # Height of BA's 0.40 line above the panel's bottom edge
    ax1.set_ylim((ba_ylim[0] - 0.40) * 0.30 / 0.40, (ba_ylim[1] - 0.40) * 0.30 / 0.40)  # ax1's 0.00/0.30 lines up with BA's 0.40/0.80
    trans_active = blended_transform_factory(ax3.transData, ax4.transData)
    active_values = means["units_active"]
    active_top = active_values.max() + (active_values.max() - active_values.min()) * 0.05
    recon_top = 0.30 * active_top / 1.0
    recon_ylim = (-recon_top * ba_bottom_frac / (1 - ba_bottom_frac), recon_top)  # ax3's fixed range, set below; its 0.00/0.30 lines up with Active Units' 0.00/1.00, 0.00 padded to match ax1
    recon_zero_frac = -recon_ylim[0] / (recon_ylim[1] - recon_ylim[0])
    active_bottom = recon_zero_frac * active_top / (recon_zero_frac - 1)
    ax4.set_ylim(active_bottom, active_top)
    
    """for seed in seeds: # Code to plot each seeded run in the background
        seed_data = combined[combined.index == seed].set_index("beta")
        x = [pos_map[b] for b in betas if b in seed_data.index]

        y_align = [seed_data.loc[b, "alignment_rmsd"] for b in betas if b in seed_data.index]
        ax1.plot(x, y_align, color=color_a, alpha=0.1, linewidth=0.5, zorder=1)
        ax1.scatter(x, y_align, color=color_a, alpha=0.15, marker="o", s=10, zorder=1)

        y_ba = [seed_data.loc[b, "transfer_test_ba"] for b in betas if b in seed_data.index]
        ax1.plot(x, y_ba, color=color_b, alpha=0.1, linewidth=0.5, transform=trans_ba, zorder=1)
        ax1.scatter(x, y_ba, color=color_b, alpha=0.15, marker="D", s=10, transform=trans_ba, zorder=1)

        y_ba_ref = [seed_data.loc[b, "test_ba"] for b in betas if b in seed_data.index]
        ax1.plot(x, y_ba_ref, color=color_b, alpha=0.1, linewidth=0.5, linestyle="--", transform=trans_ba, zorder=1)
        ax1.scatter(x, y_ba_ref, color=color_b, alpha=0.15, marker="D", s=10, transform=trans_ba, zorder=1)"""

    ax1.plot(x_pos, means.loc[betas, "test_ba"], color=color_b, linewidth=1.5, linestyle="--", alpha=0.8,
             marker="D", markersize=4, markerfacecolor="white", markeredgecolor=color_b, transform=trans_ba, zorder=4, label="Embedded Baseline (Mean BA)")
    ax1.scatter(x_pos, means.loc[betas, "test_ba"], facecolors="white", edgecolors=color_b, s=16, marker="D", transform=trans_ba, zorder=4.5)
    ax1.errorbar(x_pos, means.loc[betas, "test_ba"], yerr=ba_stds["test_ba"],
                 fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=4)

    ax1.plot(x_pos, means.loc[betas, "transfer_test_ba"], color=color_b, linewidth=1.5,
             marker="D", markersize=4, transform=trans_ba, zorder=5, label="Mean BA")
    ax1.scatter(x_pos, means.loc[betas, "transfer_test_ba"], color=color_b, s=16, marker="D", transform=trans_ba, zorder=5)
    ax1.errorbar(x_pos, means.loc[betas, "transfer_test_ba"], yerr=ba_stds["transfer_test_ba"],
                 fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=5)

    ax1.plot(x_pos, rmsd_means["alignment_rmsd"], color=color_a, linewidth=1.5,
             marker="o", markersize=4, zorder=6, label="Mean RMSD (Align.)")
    ax1.scatter(x_pos, rmsd_means["alignment_rmsd"], color=color_a, s=16, marker="o", zorder=6)
    ax1.errorbar(x_pos, rmsd_means["alignment_rmsd"], yerr=rmsd_stds["alignment_rmsd"],
                 fmt="none", ecolor=color_a, elinewidth=1.5, capsize=3, zorder=6)

    ax1.set_ylabel("  Alignment Error (RMSD)", color=color_a, size=plt.rcParams["xtick.labelsize"])
    ax2.set_ylabel("Subtype Recognition (BA)", color=color_b, size=plt.rcParams["xtick.labelsize"])
    ax1.yaxis.set_major_locator(MultipleLocator(0.05))
    ax2.yaxis.set_major_locator(MultipleLocator(0.05))
    ax1.tick_params(axis="y", labelcolor=color_a)
    ax2.tick_params(axis="y", labelcolor=color_b)
    ax1.set_xticks(x_pos)
    plt.setp(ax1.get_xticklabels(), visible=False)

    """for seed in seeds: # Code to plot each seeded run in the background
        seed_data = combined[combined.index == seed].set_index("beta")
        x = [pos_map[b] for b in betas if b in seed_data.index]
        y_recon = [seed_data.loc[b, "recon_rmsd_target"] for b in betas if b in seed_data.index]
        ax3.plot(x, y_recon, color="black", alpha=0.1, linewidth=0.5, zorder=3)
        ax3.scatter(x, y_recon, color="black", alpha=0.15, marker="o", s=10, zorder=3)"""

    ax3.plot(x_pos, rmsd_means["recon_rmsd_target"], color="black", linewidth=1.5, marker="o", markersize=4, zorder=5, label="Mean RMSD (Recon.)")
    ax3.scatter(x_pos, rmsd_means["recon_rmsd_target"], color="black", s=16, marker="o", zorder=5)
    ax3.errorbar(x_pos, rmsd_means["recon_rmsd_target"], yerr=rmsd_stds["recon_rmsd_target"], fmt="none", ecolor="black", elinewidth=1.5, capsize=3, zorder=5)
    ax3.plot(x_pos, means.loc[betas, "units_active"], color=color_c, linewidth=1.5, marker="s", markersize=4, zorder=6, label="Mean Active Units", transform=trans_active)
    ax3.scatter(x_pos, means.loc[betas, "units_active"], color=color_c, s=16, marker="s", zorder=6, transform=trans_active)
    ax3.errorbar(x_pos, means.loc[betas, "units_active"], yerr=means.loc[betas, "units_active_std"],
                 fmt="none", ecolor=color_c, elinewidth=1.5, capsize=3, transform=trans_active, zorder=6)

    ax3.set_ylabel("Reconstruction Error (RMSD)", size=plt.rcParams["xtick.labelsize"])
    ax3.set_ylim(*recon_ylim)
    ax3.yaxis.set_major_locator(MultipleLocator(0.05))
    ax4.set_ylabel("Proportion of Active Units", color=color_c, size=plt.rcParams["xtick.labelsize"])
    ax3.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax4.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax4.tick_params(axis="y", labelcolor=color_c)
    ax3.grid(axis="y", color="lightgrey", alpha=0.5)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(betas)
    ax3.set_xlabel("β (Beta)")

    fig.subplots_adjust(left=MARGIN / BASE_W, right=1 - MARGIN / BASE_W, top=1.0, bottom=0.0)
    set_ylabel_margin(ax1, PLOT_W, side="left")
    set_ylabel_margin(ax2, PLOT_W, side="right")
    set_ylabel_margin(ax3, PLOT_W, side="left")
    set_ylabel_margin(ax4, PLOT_W, side="right")

    h1, l1 = ax1.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    fig.legend(h1 + h3, l1 + l3, loc="upper center", bbox_to_anchor=(0.5, -0.80), bbox_transform=ax3.transAxes,
               ncol=2, frameon=True, edgecolor="black", facecolor="white")

    pad_canvas_for_legend(fig, BASE_W, BASE_H)

    if outfile is not None:
        outfile_save(fig, outfile, dpi=300, bbox_inches=None)

    return fig

def main():
    args = get_args()
    combined, means = betascan_plot_prep(args.results_dir, args.mu_path)
    outfile = args.outfile or os.path.join("../figures/svgs", "fig_betascan.svg")
    plot_betascan(combined, means, outfile=outfile, savestats=args.savestats)

if __name__ == "__main__":
    main()

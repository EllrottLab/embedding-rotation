#!/usr/bin/env python

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os 
import sys 
sys.path.append(os.path.abspath(".."))
from notebooks.common import outfile_save

def get_args():
    parser = argparse.ArgumentParser(description="Add Later")
    parser.add_argument("-r", "--resultsdir", default = "../results", help = "Path for results directory (Default: '../results').")
    parser.add_argument("-o", "--outfile", default="./fig42_ffnn_comparison.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the comparison stats as TSV (flag).")
    return parser.parse_args()

def create_figure_42(resultsdir, outfile, savestats=False):
    if resultsdir is None:
        resultsdir = "../results" # In Dev -> results_crossmodality

    color_rot = "#1f77b4"
    color_nn  = "#ff7f0e"
    color_bm  = "#000000"

    rppa_rot = pd.read_csv(f"{resultsdir}/stats.rppa_rot.tsv", sep="\t")
    rna_rot  = pd.read_csv(f"{resultsdir}/stats.rna_rot.tsv", sep="\t")
    rppa_nn  = pd.read_csv(f"{resultsdir}/stats.rppa_nn.tsv", sep="\t")
    rna_nn   = pd.read_csv(f"{resultsdir}/stats.rna_nn.tsv", sep="\t")
    rppa_bm  = pd.read_csv(f"{resultsdir}/stats.rppa_benchmark.tsv", sep="\t")
    rna_bm   = pd.read_csv(f"{resultsdir}/stats.rna_benchmark.tsv", sep="\t")

    nn_by_anchors = "anchors" in rppa_nn.columns # if anchors in columns, nn is per anchor count. 

    rppa_rot_seed = rppa_rot.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
    rna_rot_seed  = rna_rot.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
    rppa_rot_mean = rppa_rot_seed.groupby("anchors").mean()
    rna_rot_mean  = rna_rot_seed.groupby("anchors").mean()

    if nn_by_anchors:
        rppa_nn_seed = rppa_nn.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
        rna_nn_seed  = rna_nn.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
        rppa_nn_mean = rppa_nn_seed.groupby("anchors").mean()
        rna_nn_mean  = rna_nn_seed.groupby("anchors").mean()
    else:
        rppa_nn_seed = rppa_nn.groupby("seed")["balanced_accuracy"].mean()
        rna_nn_seed  = rna_nn.groupby("seed")["balanced_accuracy"].mean()
        rppa_nn_mean = rppa_nn_seed.mean()
        rna_nn_mean  = rna_nn_seed.mean()

    rppa_bm_max = rppa_bm.groupby("seed")["balanced_accuracy"].mean().max()
    rna_bm_max  = rna_bm.groupby("seed")["balanced_accuracy"].mean().max()

    rppa_rot_corr = rppa_rot["correlation"].mean()
    rna_rot_corr  = rna_rot["correlation"].mean()
    rppa_nn_corr  = rppa_nn["correlation"].mean()
    rna_nn_corr   = rna_nn["correlation"].mean()

    anchors = sorted(rppa_rot_seed.index.get_level_values("anchors").unique())
    seeds = rppa_rot_seed.index.get_level_values("seed").unique()

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        rows = []
        for direction, rot_m, nn_m, bm_max, rot_c, nn_c in [
            ("rna_rppa", rppa_rot_mean, rppa_nn_mean, rppa_bm_max, rppa_rot_corr, rppa_nn_corr),
            ("rppa_rna", rna_rot_mean, rna_nn_mean, rna_bm_max, rna_rot_corr, rna_nn_corr),
        ]:
            for a in anchors:
                rows.append({
                    "direction": direction, "anchors": a,
                    "rotation_ba": rot_m[a],
                    "ffnn_ba": nn_m[a] if nn_by_anchors else float(nn_m),
                    "benchmark_ba": bm_max,
                    "rotation_corr": rot_c, "ffnn_corr": nn_c,
                })
        pd.DataFrame(rows).to_csv("../benchmarking_stats/fig42_ffnn_comparison_stats.tsv", sep="\t", index=False)

    all_vals = pd.concat([rppa_rot_seed, rna_rot_seed, rppa_nn_seed, rna_nn_seed])
    ymin = all_vals.min()
    ymax = max(all_vals.max(), rppa_bm_max, rna_bm_max)
    pad = (ymax - ymin) * 0.05
    ylims = (ymin - pad, ymax + pad)

    fig, (ax_rppa, ax_rna) = plt.subplots(1, 2, figsize=(14, 4.5))

    for ax, rot_seed, rot_mean, nn_seed, nn_mean, bm_max, rot_corr, nn_corr, title in [
        (ax_rppa, rppa_rot_seed, rppa_rot_mean, rppa_nn_seed, rppa_nn_mean, rppa_bm_max, rppa_rot_corr, rppa_nn_corr, "RNA → RPPA"),
        (ax_rna,  rna_rot_seed,  rna_rot_mean,  rna_nn_seed,  rna_nn_mean,  rna_bm_max,  rna_rot_corr,  rna_nn_corr,  "RPPA → RNA")]:
        for seed in seeds:
            seed_rot = rot_seed.xs(seed, level="seed")
            ax.plot(seed_rot.index, seed_rot.values, color=color_rot, alpha=0.4, linewidth=1.5)

            if nn_by_anchors:
                seed_nn = nn_seed.xs(seed, level="seed")
                ax.plot(seed_nn.index, seed_nn.values, color=color_nn, alpha=0.4, linewidth=1.5)
            else:
                ax.axhline(y=nn_seed[seed], color=color_nn, alpha=0.4, linewidth=1.5)

        rot_max = rot_mean.max()
        ax.plot(anchors, rot_mean.loc[anchors], color=color_rot, linewidth=1.5, zorder=5, label=f"Rotation ({rot_max:.3f}, r={rot_corr:.3f})")

        if nn_by_anchors:
            nn_max = nn_mean.max()
            ax.plot(anchors, nn_mean.loc[anchors], color=color_nn, linewidth=1.5, zorder=5, label=f"FFNN ({nn_max:.3f}, r={nn_corr:.3f})")
        else:
            ax.axhline(y=nn_mean, color=color_nn, linewidth=1.5, zorder=5, label=f"FFNN ({nn_mean:.3f}, r={nn_corr:.3f})")

        ax.axhline(y=bm_max, color=color_bm, linewidth=1.5, zorder=4, linestyle="--", label=f"Max Achieved BA ({bm_max:.3f})")
        ax.set_ylim(ylims)
        ax.set_xlabel("Anchors", fontsize=14)
        ax.set_ylabel("Balanced Accuracy", fontsize=14)
        ax.set_title(title, fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(axis="y", color="lightgrey", alpha=0.5)
        ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False)

    fig.tight_layout()

    outfile_save(fig, outfile)

    return fig 

def main():
    args = get_args()
    create_figure_42(resultsdir=args.resultsdir, outfile=args.outfile, savestats=args.savestats)

if __name__ == "__main__":
    main()
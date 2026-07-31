#!/usr/bin/env python

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
sys.path.append(os.path.abspath(".."))
from common import outfile_save, get_plot_options, set_ylabel_margin

def get_args():
    parser = argparse.ArgumentParser(description="Add Later")
    parser.add_argument("-r", "--resultsdir", default = "../results/cross_modality/", help = "Path for results directory (Default: '../results/cross_modality/').")
    parser.add_argument("-o", "--outfile", default="./svgs/fig42_ffnn_comparison.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the comparison stats as TSV (flag).")
    return parser.parse_args()

def find_intersection(x_vals, y1, y2):
    '''First point where curve y1 crosses y2, linearly interpolated between the bracketing samples.'''
    diff = np.array(y1) - np.array(y2)
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) == 0:
        return None
    i = sign_changes[0]
    frac = diff[i] / (diff[i] - diff[i + 1])
    x_cross = x_vals[i] + frac * (x_vals[i + 1] - x_vals[i])
    y_cross = y1[i] + frac * (y1[i + 1] - y1[i])
    return x_cross, y_cross

def mean_se(seed_series, by=None):
    '''Returns (mean, se) across seeds, optionally grouped by `by` (e.g. "anchors").'''
    grouped = seed_series.groupby(by) if by else seed_series
    stats = grouped.agg(["mean", "std", "count"])
    return stats["mean"], stats["std"] / np.sqrt(stats["count"])

def create_figure_42(resultsdir, outfile, savestats=False):
    if resultsdir is None:
        resultsdir = "../results/cross_modality/"

    color_rot = "#1f77b4"
    color_nn  = "#f669b3"
    color_bm  = "#000000"

    FS_LABEL  = plt.rcParams["axes.labelsize"]
    FS_TITLE  = plt.rcParams["axes.titlesize"]
    FS_TICK   = plt.rcParams["xtick.labelsize"]
    FS_LEGEND = plt.rcParams["legend.fontsize"]

    rppa_rot = pd.read_csv(f"{resultsdir}/stats.rppa_rot.tsv", sep="\t")
    rna_rot  = pd.read_csv(f"{resultsdir}/stats.rna_rot.tsv", sep="\t")
    rppa_nn  = pd.read_csv(f"{resultsdir}/stats.rppa_nn.tsv", sep="\t")
    rna_nn   = pd.read_csv(f"{resultsdir}/stats.rna_nn.tsv", sep="\t")
    rppa_bm  = pd.read_csv(f"{resultsdir}/stats.rppa_benchmark.tsv", sep="\t")
    rna_bm   = pd.read_csv(f"{resultsdir}/stats.rna_benchmark.tsv", sep="\t")

    nn_by_anchors = "anchors" in rppa_nn.columns # if anchors in columns, nn is per anchor count. 

    rppa_rot_seed = rppa_rot.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
    rna_rot_seed  = rna_rot.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
    rppa_rot_mean, rppa_rot_se = mean_se(rppa_rot_seed, by="anchors")
    rna_rot_mean,  rna_rot_se  = mean_se(rna_rot_seed, by="anchors")

    if nn_by_anchors:
        rppa_nn_seed = rppa_nn.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
        rna_nn_seed  = rna_nn.groupby(["anchors", "seed"])["balanced_accuracy"].mean()
        rppa_nn_mean, rppa_nn_se = mean_se(rppa_nn_seed, by="anchors")
        rna_nn_mean,  rna_nn_se  = mean_se(rna_nn_seed, by="anchors")
    else:
        rppa_nn_seed = rppa_nn.groupby("seed")["balanced_accuracy"].mean()
        rna_nn_seed  = rna_nn.groupby("seed")["balanced_accuracy"].mean()
        rppa_nn_mean, rppa_nn_se = mean_se(rppa_nn_seed)
        rna_nn_mean,  rna_nn_se  = mean_se(rna_nn_seed)

    rppa_bm_max = rppa_bm.groupby("seed")["balanced_accuracy"].mean().max()
    rna_bm_max  = rna_bm.groupby("seed")["balanced_accuracy"].mean().max()

    rppa_rot_corr = rppa_rot["correlation"].mean()
    rna_rot_corr  = rna_rot["correlation"].mean()
    rppa_nn_corr  = rppa_nn["correlation"].mean()
    rna_nn_corr   = rna_nn["correlation"].mean()

    anchors = sorted(rppa_rot_seed.index.get_level_values("anchors").unique())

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

    opts = get_plot_options()
    MARGIN = opts["ylabel_margin"] + 0.1  # cross-modality figures sit 0.1in farther out than the shared baseline
    FIG_WIDTH = MARGIN + opts["fullwidth"]  # matches fig23/fig41's own canvas width
    PANEL_W = opts["fullwidth"] / 2  # total 2-panel plot-box is fullwidth; each panel is half of that
    PLOT_H = 2.0  # fullwidth height, rounded up to the nearest quarter inch

    fig, (ax_rppa, ax_rna) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 4.5), sharey=True, gridspec_kw={"wspace": 0})

    for ax, rot_mean, rot_se, nn_mean, nn_se, bm_max, title in [
        (ax_rppa, rppa_rot_mean, rppa_rot_se, rppa_nn_mean, rppa_nn_se, rppa_bm_max, "RNA to RPPA"),
        (ax_rna,  rna_rot_mean,  rna_rot_se,  rna_nn_mean,  rna_nn_se,  rna_bm_max,  "RPPA to RNA")]:
        rot_max = rot_mean.max()
        ax.plot(anchors, rot_mean.loc[anchors], color=color_rot, linewidth=1.5, zorder=5, label=f"Rotation")
        ax.fill_between(anchors, (rot_mean - rot_se).loc[anchors], (rot_mean + rot_se).loc[anchors], color=color_rot, alpha=0.2, edgecolor="none", zorder=3)

        if nn_by_anchors:
            nn_max = nn_mean.max()
            ax.plot(anchors, nn_mean.loc[anchors], color=color_nn, linewidth=1.5, zorder=5, label=f"FFNN")
            ax.fill_between(anchors, (nn_mean - nn_se).loc[anchors], (nn_mean + nn_se).loc[anchors], color=color_nn, alpha=0.2, edgecolor="none", zorder=3)
        else:
            ax.axhline(y=nn_mean, color=color_nn, linewidth=1.5, zorder=5, label=f"FFNN")
            ax.axhspan(nn_mean - nn_se, nn_mean + nn_se, color=color_nn, alpha=0.2, edgecolor="none", zorder=3)

        ax.axhline(y=bm_max, color=color_bm, linewidth=1.5, zorder=4, linestyle="--", label=f"Ceiling BA")

        nn_y = nn_mean.loc[anchors].values if nn_by_anchors else np.full(len(anchors), nn_mean)
        crossing = find_intersection(anchors, rot_mean.loc[anchors].values, nn_y)
        if crossing is not None:
            x_cross, y_cross = crossing
            ax.scatter([x_cross], [y_cross], color="black", s=25, zorder=6, edgecolor="white", linewidth=0.8)
            ax.annotate(f"n={x_cross:.0f}", xy=(x_cross, y_cross), xytext=(8, -12),
                        textcoords="offset points", ha="left", va="top", fontsize=FS_TICK, zorder=6)

        ax.set_ylim(ylims)
        ax.set_xlabel("Anchors or Training Set Size", fontsize=FS_LABEL)
        if ax is ax_rppa:
            ax.set_ylabel("Subtype Recognition (Mean BA)", fontsize=FS_LABEL)
        else:
            ax.tick_params(labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=FS_TITLE)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(axis="y", color="lightgrey", alpha=0.5)
        ax.legend(fontsize=FS_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.625), ncol=1, frameon=False)

    fig.tight_layout()
    fig_w, fig_h = fig.get_size_inches()
    pos = ax_rppa.get_position()
    top_margin_in = (1 - pos.y1) * fig_h
    bottom_margin_in = pos.y0 * fig_h
    new_fig_h = top_margin_in + PLOT_H + bottom_margin_in

    left = MARGIN / fig_w
    right = left + opts["fullwidth"] / fig_w
    top = 1 - top_margin_in / new_fig_h
    bottom = bottom_margin_in / new_fig_h

    fig.set_size_inches(fig_w, new_fig_h)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=0)
    set_ylabel_margin(ax_rppa, PANEL_W, side="left")

    outfile_save(fig, outfile)

    return fig 

def main():
    args = get_args()
    create_figure_42(resultsdir=args.resultsdir, outfile=args.outfile, savestats=args.savestats)

if __name__ == "__main__":
    main()
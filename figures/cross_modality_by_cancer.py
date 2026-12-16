#!/usr/bin/env python3

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.transforms import blended_transform_factory, offset_copy
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from matplotlib import colormaps
sys.path.append(os.path.abspath(".."))
from common import outfile_save, outfile_arg, get_plot_options, set_ylabel_margin

def get_args():
    parser = argparse.ArgumentParser(description="Per-cancer FFNN vs Projection subtype recognition (BA) relative to the true-data baseline, comparable to gene_split_by_cancer.py's bottom panels (no RMSD). Both transformation directions are stacked in one figure.")
    parser.add_argument("-r", "--resultsdir", default="../results/cross_modality/", help="Path for results directory (Default: '../results/cross_modality/').")
    parser.add_argument("--proj_anchors", type=int, default=400, help="Anchor count to use for the Projection method's per-cancer snapshot (Default: 400).")
    parser.add_argument("--nn_anchors", type=int, default=4000, help="Anchor count to use for the FFNN method's per-cancer snapshot (Default: 4000, the largest tested).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_by_cancer.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the comparison stats as TSV (flag).")
    return parser.parse_args()

def prepare_data(direction, resultsdir="../results/cross_modality/", proj_anchors=400, nn_anchors=4000, savestats=False):
    '''
    Prepares per-cancer Delta BA (FFNN and Projection vs true-data baseline) for a single cross-modality direction.
        - direction: "rna_to_rppa" or "rppa_to_rna"
        - proj_anchors / nn_anchors: single anchor count snapshot per method (Projection and FFNN are evaluated at different points, so each has ownanchor count.
    Returns (delta_df, baseline_ba, direction_label)
    '''
    if direction == "rna_to_rppa":
        proj_file, nn_file, bm_file = "rppa_rot", "rppa_nn", "rppa_benchmark"
        direction_label = "RNA to RPPA"
    elif direction == "rppa_to_rna":
        proj_file, nn_file, bm_file = "rna_rot", "rna_nn", "rna_benchmark"
        direction_label = "RPPA to RNA"
    else:
        raise ValueError(f"Invalid direction: {direction}. Expected 'rna_to_rppa' or 'rppa_to_rna'.")

    proj = pd.read_csv(f"{resultsdir}/stats.{proj_file}.tsv", sep="\t")
    nn = pd.read_csv(f"{resultsdir}/stats.{nn_file}.tsv", sep="\t")
    bm = pd.read_csv(f"{resultsdir}/stats.{bm_file}.tsv", sep="\t")

    proj = proj[proj["num_anchors"] == proj_anchors]
    nn = nn[nn["num_anchors"] == nn_anchors]
    if proj.empty:
        raise ValueError(f"No rows in stats.{proj_file}.tsv with num_anchors == {proj_anchors}.")
    if nn.empty:
        raise ValueError(f"No rows in stats.{nn_file}.tsv with num_anchors == {nn_anchors}.")

    baseline_ba = bm.groupby("tissue")["ba"].mean()
    proj_seed = proj.groupby(["tissue", "seed"])["ba"].mean()
    nn_seed = nn.groupby(["tissue", "seed"])["ba"].mean()

    proj_delta = proj_seed.sub(baseline_ba, level="tissue").rename("delta_ba").reset_index()
    proj_delta["method"] = "rotation"
    nn_delta = nn_seed.sub(baseline_ba, level="tissue").rename("delta_ba").reset_index()
    nn_delta["method"] = "ffnn"
    delta_df = pd.concat([proj_delta, nn_delta], ignore_index=True)

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        delta_df.to_csv(f"../benchmarking_stats/cross_modality_by_cancer_{direction}_stats.tsv", sep="\t", index=False)
        print(f"Saved ../benchmarking_stats/cross_modality_by_cancer_{direction}_stats.tsv")
        baseline_ba.rename("baseline_ba").to_csv(f"../benchmarking_stats/cross_modality_by_cancer_{direction}_baseline.tsv", sep="\t")
        print(f"Saved ../benchmarking_stats/cross_modality_by_cancer_{direction}_baseline.tsv")

    return delta_df, baseline_ba, direction_label

def compute_block_dims(n_tissues):
    '''Height (inches) of one direction's [main panel, baseline strip] block, as used by create_figure.'''
    opts = get_plot_options()
    PLOT_W = opts["fullwidth"]
    GENE_SPLIT_PLOT_H = 3.5  # gene_split_by_cancer's own figure height, split across its 2 main panels + 1 strip
    cell_width_in = PLOT_W / n_tissues  # exact: axes width is pinned to PLOT_W by the left/right margins in create_figure
    height_strip = cell_width_in  # square strip cells, matching gene_split_by_cancer
    height_main = (GENE_SPLIT_PLOT_H - cell_width_in) / 2  # matches gene_split_by_cancer's own per-panel height
    return height_main, height_strip

def create_block(fig, delta_df, baseline_ba, direction_label, tissues, proj_anchors, nn_anchors,
                 left, width, bottom_main, height_main, bottom_strip, height_strip,
                 ylim, color_proj, color_nn, cell_width_in, color_vmin, color_vmax):
    '''Draws one direction's [delta panel, baseline-BA strip, own colorbar] block at fixed inch-derived positions.'''
    FS_TITLE = plt.rcParams["axes.titlesize"]
    FS_TICK = plt.rcParams["xtick.labelsize"]
    x = np.arange(len(tissues))
    xlim = (-0.5, len(tissues) - 0.5)
    boundaries = np.arange(len(tissues) + 1) - 0.5
    dodge = 0.15

    ax_delta = fig.add_axes([left, bottom_main, width, height_main])
    ax_base = fig.add_axes([left, bottom_strip, width, height_strip], sharex=ax_delta)

    for i, tissue in enumerate(tissues):
        y_proj = delta_df[(delta_df["tissue"] == tissue) & (delta_df["method"] == "rotation")]["delta_ba"]
        if len(y_proj) > 0:
            ax_delta.errorbar(x[i] - dodge, y_proj.mean(), yerr=y_proj.std(), fmt="D", color=color_proj, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        y_nn = delta_df[(delta_df["tissue"] == tissue) & (delta_df["method"] == "ffnn")]["delta_ba"]
        if len(y_nn) > 0:
            ax_delta.errorbar(x[i] + dodge, y_nn.mean(), yerr=y_nn.std(), fmt="^", color=color_nn, markersize=3, capsize=2, linewidth=1.5, zorder=3)

    ax_delta.axhline(y=0, color="black", linestyle="--", linewidth=1.5, alpha=0.8, zorder=1)
    ax_delta.set_axisbelow(True)
    ax_delta.set_xlim(xlim)
    ax_delta.set_ylim(ylim)
    ax_delta.set_xticks(boundaries, minor=True)
    ax_delta.tick_params(axis="x", which="minor", length=0)
    ax_delta.tick_params(axis="x", which="major", labelbottom=False, length=0)
    ax_delta.grid(axis="x", which="minor", color="lightgrey", alpha=0.5)
    ax_delta.set_ylabel("Δ Subtype Recognition (BA)", color="black", size=FS_TICK)
    ax_delta.tick_params(axis="y", labelsize=FS_TICK)
    ax_delta.yaxis.set_major_locator(MaxNLocator(prune="upper"))
    set_ylabel_margin(ax_delta, width * fig.get_size_inches()[0], side="left")
    ax_delta.set_title(direction_label, fontsize=FS_TITLE)
    mean_ba = baseline_ba.mean()
    cmap = colormaps["PuOr"]
    norm = Normalize(vmin=color_vmin, vmax=color_vmax)  # shared across both blocks
    for i, tissue in enumerate(tissues):
        ax_base.add_patch(mpatches.Rectangle(
            (i - 0.5, 0), 1, 1, facecolor=cmap(norm(baseline_ba[tissue])), linewidth=0.5, edgecolor="lightgrey"))

    ax_base.set_xlim(xlim)
    ax_base.set_ylim(0, 1)
    ax_base.set_yticks([0.5])
    ax_base.set_yticklabels(["Native\nBaseline"], size=FS_TICK)
    ax_base.tick_params(axis="y", length=0)
    ax_base.set_xticks(boundaries, minor=True)
    ax_base.tick_params(axis="x", which="minor", length=0)
    ax_base.grid(axis="x", which="minor", color="lightgrey", alpha=0.5)
    ax_base.spines["top"].set_visible(False)
    ax_delta.spines["bottom"].set_visible(True)
    ax_base.set_xticks(x)
    ax_base.set_xticklabels(tissues, size=FS_TICK, rotation=90, ha="center")

    cbar_width_frac = cell_width_in / fig.get_size_inches()[0]
    cbar_ax = fig.add_axes([left + width, bottom_strip, cbar_width_frac, height_main + height_strip])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    max_ba = color_vmax  # shared across blocks
    min_ba = color_vmin
    tick_thresh = (color_vmax - color_vmin) * 0.035
    reserved = (mean_ba, max_ba, min_ba)
    cbar.set_ticks([t for t in cbar.get_ticks()
                     if color_vmin <= t <= color_vmax and all(abs(t - r) > tick_thresh for r in reserved)])
    cbar.ax.set_ylim(color_vmin, color_vmax)
    cbar.ax.axhline(mean_ba, color="black", linewidth=2)
    cbar.ax.axhline(max_ba, color="black", linewidth=2)
    cbar.ax.axhline(min_ba, color="black", linewidth=2)
    trans = blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
    for val in baseline_ba.values:
        cbar.ax.plot([0, 0.2], [val, val], color="black", linewidth=1.0, alpha=0.6, transform=trans)

    pad_pts = plt.rcParams["ytick.major.pad"]
    offset_trans = offset_copy(trans, fig=fig, x=pad_pts, y=0, units="points")
    cbar.ax.text(1, mean_ba, f"{mean_ba:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
    cbar.ax.text(1, max_ba, f"{max_ba:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
    cbar.ax.text(1, min_ba, f"{min_ba:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
    cbar.ax.tick_params(labelsize=FS_TICK)

    return ax_delta

def create_figure(
        direction_data,
        proj_anchors,
        nn_anchors,
        outfile=None,
        color_proj="#1f77b4",
        color_nn="#f669b3"):
    '''Creates per-cancer Delta BA (Projection and FFNN vs true-data baseline) with a Mean BA heatmap strip, comparable to gene_split_by_cancer's bottom two panels (no RMSD).
        - direction_data: list of (delta_df, baseline_ba, direction_label) tuples from prepare_data, one per direction.'''

    opts = get_plot_options()
    MARGIN = opts["ylabel_margin"]
    PLOT_W = opts["fullwidth"]
    FIG_WIDTH = MARGIN + PLOT_W
    GAP_IN = 0.9

    tissues = direction_data[0][1].sort_values(ascending=False).index
    height_main, height_strip = compute_block_dims(len(tissues))
    cell_width_in = height_strip  # square cells, could be edited later
    all_delta = pd.concat([d[0]["delta_ba"] for d in direction_data])
    pad = (all_delta.max() - all_delta.min()) * 0.1
    ylim = (all_delta.min() - pad, all_delta.max() + pad)
    all_baseline = pd.concat([d[1] for d in direction_data])
    color_vmin, color_vmax = all_baseline.min(), all_baseline.max()

    block_h = height_main + height_strip
    FIG_HEIGHT = 2 * block_h + GAP_IN
    left = MARGIN / FIG_WIDTH
    width = PLOT_W / FIG_WIDTH

    with plt.rc_context({"font.family": "sans-serif", "font.size": plt.rcParams["xtick.labelsize"]}):
        fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
        top_main_bottom = FIG_HEIGHT - height_main
        top_strip_bottom = top_main_bottom - height_strip
        bot_main_bottom = top_strip_bottom - GAP_IN - height_main
        bot_strip_bottom = bot_main_bottom - height_strip

        block_positions = [
            (top_main_bottom / FIG_HEIGHT, height_main / FIG_HEIGHT, top_strip_bottom / FIG_HEIGHT, height_strip / FIG_HEIGHT),
            (bot_main_bottom / FIG_HEIGHT, height_main / FIG_HEIGHT, bot_strip_bottom / FIG_HEIGHT, height_strip / FIG_HEIGHT)]

        axes_delta = []
        for (delta_df, baseline_ba, direction_label), (bottom_main, h_main, bottom_strip, h_strip) in zip(direction_data, block_positions):
            ax_delta = create_block(
                fig, delta_df, baseline_ba, direction_label, tissues, proj_anchors, nn_anchors,
                left, width, bottom_main, h_main, bottom_strip, h_strip,
                ylim, color_proj, color_nn, cell_width_in, color_vmin, color_vmax)
            axes_delta.append(ax_delta)

        series_handles = [
            Line2D([0], [0], color=color_proj, marker="D", markersize=5, linewidth=1.5, label=f"Rotation (Input, Mean ΔBA, n={proj_anchors})"),
            Line2D([0], [0], color=color_nn, marker="^", markersize=5, linewidth=1.5, label=f"FFNN (Input, Mean ΔBA, n={nn_anchors})"),
            Line2D([0], [0], color="black", linestyle="--", linewidth=1.5, label="Native Baseline (Δ = 0)")]

        fig.legend(handles=series_handles, bbox_to_anchor=(left + width / 2, -0.15), loc="upper center",
                   ncol=3, frameon=True, edgecolor="black", facecolor="white")

        outfile_save(fig, outfile)

    return fig

def main():
    args = get_args()
    direction_data = [
        prepare_data(
            direction=direction,
            resultsdir=args.resultsdir,
            proj_anchors=args.proj_anchors,
            nn_anchors=args.nn_anchors,
            savestats=args.savestats)
        for direction in ["rna_to_rppa", "rppa_to_rna"]]

    create_figure(
        direction_data,
        proj_anchors=args.proj_anchors,
        nn_anchors=args.nn_anchors,
        outfile=args.outfile)

if __name__ == "__main__":
    main()
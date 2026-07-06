#!/usr/bin/env python3

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.transforms import blended_transform_factory, offset_copy
from matplotlib.cm import ScalarMappable
from matplotlib import colormaps
from matplotlib.ticker import MultipleLocator
sys.path.append(os.path.abspath(".."))
from common import outfile_save, get_datatype_colors
from fig23_rmsd_recognition_by_cancer import get_cancer_datatypes, prepare_data_23

def get_args():
    parser = argparse.ArgumentParser(description="Add Later")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="List of dims to evaluate (Default: [64, 128, 256, 512, 768, 1024, 1280]).")
    parser.add_argument("-t", "--transformdim", default= None, help="Model Dim to use for transform (Default: None -> Choose Best BA for EACH transformation).")
    parser.add_argument("-r", "--resultsdir", default = "../results_crossmodality", help = "Path for results directory (Default: '../results_crossmodality').")
    parser.add_argument("--directresultsdir", default = "../results_crossmodality_direct", help = "Path for direct-hop results directory (Default: '../results_crossmodality_direct').")
    parser.add_argument("-o", "--outfile", default="./fig41_cross_modality.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined cross-modality stats as TSV (flag).")
    return parser.parse_args()

def best_dim(hop2):
    return int(hop2.groupby("dim")["transfer_test_balanced"].mean().idxmax())

def prepare_data_41(dims, resultsdir, transformdim, directresultsdir="../results_crossmodality_direct"):
    transform_a_hop1 = prepare_data_23(
        dims=dims,
        resultsdir=resultsdir,
        jsonbase="meth->rna",
        rmsd_sort_col="rmsd_rna_from_meth",
        load_set1comp=False,
        aggregate_seed=False)
    transform_a_hop2 = prepare_data_23(
        dims=dims,
        resultsdir=resultsdir,
        jsonbase="meth->rppa",
        rmsd_sort_col="rmsd_rppa_from_meth",
        load_set1comp=False,
        aggregate_seed=False)
    transform_a_direct = prepare_data_23(
        dims=dims,
        resultsdir=directresultsdir,
        jsonbase="meth->rppa_direct",
        rmsd_sort_col="rmsd_rppa_from_meth_direct",
        load_set1comp=False,
        aggregate_seed=False)
    transform_b_hop1 = prepare_data_23(
        dims=dims,
        resultsdir=resultsdir,
        jsonbase="rppa->rna",
        rmsd_sort_col="rmsd_rna_from_rppa",
        load_set1comp=False,
        aggregate_seed=False)
    transform_b_hop2 = prepare_data_23(
        dims=dims,
        resultsdir=resultsdir,
        jsonbase="rppa->meth",
        rmsd_sort_col="rmsd_meth_from_rppa",
        load_set1comp=False,
        aggregate_seed=False)
    transform_b_direct = prepare_data_23(
        dims=dims,
        resultsdir=directresultsdir,
        jsonbase="rppa->meth_direct",
        rmsd_sort_col="rmsd_meth_from_rppa_direct",
        load_set1comp=False,
        aggregate_seed=False)

    if transformdim is None:
        best_dim_a = best_dim(transform_a_hop2)
        best_dim_b = best_dim(transform_b_hop2)
        print(f"Transform A (meth->rna->rppa) best dim: {best_dim_a}") # When running with script, choose best dim.
        print(f"Transform B (rppa->rna->meth) best dim: {best_dim_b}")
    else:
        best_dim_a = int(transformdim)
        best_dim_b = int(transformdim)

    return transform_a_hop1, transform_a_hop2, transform_a_direct, transform_b_hop1, transform_b_hop2, transform_b_direct, best_dim_a, best_dim_b

def save_stats_41(transform_a_hop1, transform_a_hop2, transform_a_direct, transform_b_hop1, transform_b_hop2, transform_b_direct, best_dim_a, best_dim_b):
    if not os.path.exists("../benchmarking_stats"):
        os.makedirs("../benchmarking_stats")
    for df, label in [
        (transform_a_hop1, "meth_rna"),
        (transform_a_hop2, "meth_rppa"),
        (transform_a_direct, "meth_rppa_direct"),
        (transform_b_hop1, "rppa_rna"),
        (transform_b_hop2, "rppa_meth"),
        (transform_b_direct, "rppa_meth_direct"),
    ]:
        df.to_csv(f"../benchmarking_stats/fig41_{label}_stats.tsv", sep="\t", index=False)
    pd.DataFrame([
        {"transform": "meth->rna->rppa", "best_dim": best_dim_a},
        {"transform": "rppa->rna->meth", "best_dim": best_dim_b},
    ]).to_csv("../benchmarking_stats/fig41_best_dims.tsv", sep="\t", index=False)

def create_figure_41(
        transform_a_hop1,
        transform_a_hop2,
        transform_a_direct,
        transform_b_hop1,
        transform_b_hop2,
        transform_b_direct,
        best_dim_a,
        best_dim_b,
        metric="f1",
        outfile=None,
        color_a="#ff7f0e",
        color_b="#1f77b4",
        color_c="#2ca02c",
        color_ba="#1f77b4",
        color_rmsd="#d62728"):

    FS_LABEL = 14
    FS_TICK = 10
    FS_LEGEND = 10
    FS_DIM = 10
    DODGE = 0.3

    datatype_colors = get_datatype_colors()
    joined = get_cancer_datatypes()
    j = joined.set_index("Cancer Cohort")

    tissue_f1 = transform_a_hop2[transform_a_hop2["dim"] == best_dim_a].groupby("tissue")["test_standard"].mean()
    tissues = tissue_f1.sort_values(ascending=False).index

    x = np.arange(len(tissues))
    xlim = (-0.5, len(tissues) - 0.5)
    boundaries = np.arange(len(tissues) + 1) - 0.5

    FIG_WIDTH = 12
    LEFT, RIGHT, TOP = 0.10, 0.665, 0.97
    MAIN_PANEL_IN = 2.134  # matches fig23_rmsd_recognition_by_cancer's own measured Delta-F1/RMSD panel height
    SPACER_IN = 0.15

    cell_width_in = FIG_WIDTH * (RIGHT - LEFT) / len(tissues)
    strip_in = cell_width_in  # square strip cells, matching fig23's Mean F1 strip

    height_ratios_in = [MAIN_PANEL_IN, MAIN_PANEL_IN, strip_in, SPACER_IN,
                        MAIN_PANEL_IN, MAIN_PANEL_IN, strip_in, strip_in]
    bottom_default = plt.rcParams["figure.subplot.bottom"]
    fig_height = sum(height_ratios_in) / (TOP - bottom_default)

    with plt.rc_context({"font.family": "sans-serif", "font.size": FS_TICK}): # Nasty Plotting Code
        fig = plt.figure(figsize=(FIG_WIDTH, fig_height))

        gs = gridspec.GridSpec(8, 1, height_ratios=height_ratios_in, hspace=0)

        ax_b_f1   = fig.add_subplot(gs[0])
        ax_b_rmsd = fig.add_subplot(gs[1], sharex=ax_b_f1)
        ax_b_base = fig.add_subplot(gs[2], sharex=ax_b_f1)
        ax_a_f1   = fig.add_subplot(gs[4])
        ax_a_rmsd = fig.add_subplot(gs[5], sharex=ax_a_f1)
        ax_a_base = fig.add_subplot(gs[6], sharex=ax_a_f1)
        ax_strip2 = fig.add_subplot(gs[7], sharex=ax_a_f1)

        fig.subplots_adjust(top=TOP, right=RIGHT, left=LEFT)

        cbar_info = []
        dim_panel_info = []
        f1_axes = []
        rmsd_axes = []

        for (ax_f1, ax_rmsd, ax_base,
             hop1, hop2, direct, best_dim, rmsd_col1, rmsd_col2, rmsd_col_direct, baseline_rmsd_col,
             direction_label, f1_row, base_row) in [
            (ax_b_f1, ax_b_rmsd, ax_b_base,
             transform_b_hop1, transform_b_hop2, transform_b_direct, best_dim_b,
             "rmsd_rna_from_rppa", "rmsd_meth_from_rppa", "rmsd_meth_from_rppa_direct", "rmsd_meth_baseline",
             "RPPA → METH", 0, 2),
            (ax_a_f1, ax_a_rmsd, ax_a_base,
             transform_a_hop1, transform_a_hop2, transform_a_direct, best_dim_a,
             "rmsd_rna_from_meth", "rmsd_rppa_from_meth", "rmsd_rppa_from_meth_direct", "rmsd_rppa_baseline",
             "METH → RPPA", 4, 6),
        ]:
            hop1_dim = hop1[hop1["dim"] == best_dim]
            hop2_dim = hop2[hop2["dim"] == best_dim]
            direct_dim = direct[direct["dim"] == best_dim]

            for i, tissue in enumerate(tissues):
                for hop_df, color, offset in [
                    (hop1_dim, color_a, -DODGE),
                    (hop2_dim, color_b, 0.0),
                    (direct_dim, color_c, DODGE)]:
                    y = hop_df[hop_df["tissue"] == tissue]["delta_standard"]
                    if len(y) > 0:
                        ax_f1.errorbar(x[i] + offset, y.mean(), yerr=y.std(), fmt="o", color=color,
                                       markersize=4, capsize=3, linewidth=1.5, zorder=3)

            ax_f1.axhline(y=0, color="black", linestyle="--", linewidth=1.5, alpha=0.8, zorder=1)
            ax_f1.set_ylabel(f"Δ Mean {metric.upper()}", color="black", size=FS_LABEL)
            ax_f1.tick_params(axis="y", labelcolor="black", labelsize=FS_TICK)
            f1_axes.append(ax_f1)

            for i, tissue in enumerate(tissues):
                for hop_df, rmsd_col, color, offset in [
                    (hop1_dim, rmsd_col1, color_a, -DODGE),
                    (hop2_dim, rmsd_col2, color_b, 0.0),
                    (direct_dim, rmsd_col_direct, color_c, DODGE)]:
                    y = hop_df[hop_df["tissue"] == tissue][rmsd_col]
                    if len(y) > 0:
                        ax_rmsd.errorbar(x[i] + offset, y.mean(), yerr=y.std(), fmt="o", color=color,
                                         markersize=4, capsize=3, linewidth=1.5, zorder=3)

            baseline_rmsd = hop2_dim.groupby("tissue")[baseline_rmsd_col].mean().mean()
            ax_rmsd.axhline(y=baseline_rmsd, color = "black", linestyle="--", linewidth=1.2, alpha=0.7, zorder=1)
            ax_rmsd.set_ylabel("Mean RMSD", size=FS_LABEL)
            ax_rmsd.tick_params(axis="y", labelsize=FS_TICK)
            ax_rmsd.yaxis.set_major_locator(MultipleLocator(0.05))
            rmsd_axes.append(ax_rmsd)

            ax_rmsd.spines["bottom"].set_visible(True)
            ax_base.spines["bottom"].set_visible(True)
            ax_base.spines["top"].set_visible(False)

            tissue_f1 = hop2_dim.groupby("tissue")["test_standard"].mean()
            mean_f1 = tissue_f1.mean()
            cmap = colormaps["PuOr"]
            norm = Normalize(vmin=tissue_f1.min(), vmax=tissue_f1.max())

            for i, tissue in enumerate(tissues):
                ax_base.add_patch(mpatches.Rectangle(
                    (i-0.5, 0), 1, 1,
                    color=cmap(norm(tissue_f1.get(tissue, 0))),
                    linewidth=0.5, edgecolor="black"))

            ax_base.set_xlim(xlim)
            ax_base.set_ylim(0, 1)
            ax_base.set_yticks([0.5])
            ax_base.set_yticklabels([f"Mean {metric.upper()}"], size=FS_TICK)
            ax_base.tick_params(axis="y", length=0)
            ax_base.set_xticks(boundaries, minor=True)
            ax_base.tick_params(axis="x", which="minor", length=0)
            ax_base.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)

            cbar_info.append((ax_f1, ax_base, cmap, norm, tissue_f1, mean_f1))

            fig.canvas.draw()
            mid_y = (ax_f1.get_position().y1 + ax_base.get_position().y0) / 2
            fig.text(0.01, mid_y, direction_label, va="center", ha="center",
                     rotation=90, size=FS_LABEL + 2, fontweight="bold")

            dim_panel_info.append((hop1, hop2, best_dim, rmsd_col2, f1_row, base_row))

        f1_min = min(ax.get_ylim()[0] for ax in f1_axes)
        f1_max = max(ax.get_ylim()[1] for ax in f1_axes)
        for ax in f1_axes:
            ax.set_ylim(f1_min, f1_max)

        rmsd_min = min(ax.get_ylim()[0] for ax in rmsd_axes)
        rmsd_max = max(ax.get_ylim()[1] for ax in rmsd_axes)
        for ax in rmsd_axes:
            ax.set_ylim(rmsd_min, rmsd_max)

        for ax in [ax_b_f1, ax_b_rmsd, ax_b_base, ax_a_f1, ax_a_rmsd, ax_a_base]:
            ax.set_axisbelow(True)
            ax.set_xlim(xlim)
            ax.set_xticks(boundaries, minor=True)
            ax.tick_params(axis="x", which="minor", length=0)
            ax.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis="x", which="major", length=0, labelbottom=False)

        for strip_ax, ylabel, col in [
            (ax_strip2, "Diagnosis", "Original Data Type"),
        ]:
            for i, tissue in enumerate(tissues):
                dt = j.loc[tissue, col] if tissue in j.index else "Other"
                strip_ax.add_patch(mpatches.Rectangle(
                    (i-0.5, 0), 1, 1,
                    color=datatype_colors.get(dt, "#000000ff"),
                    linewidth=0.5, edgecolor="black"))
            strip_ax.set_xlim(xlim)
            strip_ax.set_ylim(0, 1)
            strip_ax.set_yticks([0.5])
            strip_ax.set_yticklabels([ylabel], size=FS_TICK)
            strip_ax.tick_params(axis="y", length=0)
            strip_ax.set_xticks(boundaries, minor=True)
            strip_ax.tick_params(axis="x", which="minor", length=0)
            strip_ax.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)
            strip_ax.spines["top"].set_visible(False)
            strip_ax.spines["bottom"].set_visible(True)
            strip_ax.tick_params(axis="x", which="major", length=0, labelbottom=False)

        ax_strip2.set_xticks(x)
        ax_strip2.set_xticklabels(tissues, size=FS_TICK, rotation=90, ha="right")
        ax_strip2.tick_params(axis="x", which="major", labelbottom=True)

        series_handles = [
            Line2D([0], [0], color=color_a, marker="o", markersize=5, linewidth=1.5, label="Intermediate (→ RNA)"),
            Line2D([0], [0], color=color_b, marker="o", markersize=5, linewidth=1.5, label="Two-Hop (Full Transform)"),
            Line2D([0], [0], color=color_c, marker="o", markersize=5, linewidth=1.5, label="Direct Transform"),]
        
        all_dt = set(j["Original Data Type"])
        type_patches = [mpatches.Patch(color=datatype_colors[dt], label=dt)
                        for dt in sorted(all_dt) if dt in datatype_colors]
        type_leg = fig.legend(handles=type_patches, bbox_to_anchor=(0.25, -0.02), loc="upper center",
                              fontsize=FS_LEGEND, title="Data Type", title_fontsize=FS_LEGEND,
                              ncol=2, frameon=False)
        fig.add_artist(type_leg)
        fig.legend(handles=series_handles, bbox_to_anchor=(0.65, -0.02), loc="upper center",
                   fontsize=FS_LEGEND, title="Series", title_fontsize=FS_LEGEND, frameon=False)

        fig.canvas.draw()
        dim_axes_ba = []
        dim_axes_rmsd = []
        cbar_width = 0.02
        dim_width = 0.225

        for panel_idx, ((ax_top, ax_bot, cmap, norm, tissue_f1, mean_f1),
            (hop1, hop2, best_dim, rmsd_col2, f1_row, base_row)) in \
                enumerate(zip(cbar_info, dim_panel_info)):

            pos_top = ax_top.get_position()
            pos_bot = ax_bot.get_position()
            panel_y0 = pos_bot.y0
            panel_h = pos_top.y1 - pos_bot.y0

            cbar_x = pos_top.x1
            cbar_ax = fig.add_axes([cbar_x, panel_y0, cbar_width, panel_h])
            sm = ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cbar_ax)
            cbar.ax.yaxis.set_ticks_position("right")
            cbar.ax.yaxis.set_label_position("right")
            cbar.ax.axhline(mean_f1, color="black", linewidth=2)
            trans = blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
            for val in tissue_f1.values:
                cbar.ax.plot([0, 0.2], [val, val], color="black", linewidth=0.8, alpha=0.6, transform=trans)
            cbar.ax.tick_params(axis="y", which="both", left=False, right=True,
                                 labelleft=False, labelright=True, labelsize=FS_TICK)

            pad_pts = plt.rcParams["ytick.major.pad"]
            offset_trans = offset_copy(
                blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData),
                fig=fig, x=pad_pts, y=0, units="points")
            cbar.ax.text(1, mean_f1, f"{mean_f1:.2f}", transform=offset_trans,
                         va="center", ha="left", fontsize=FS_TICK, fontweight="bold")

            dim_x = cbar_x + cbar_width + 0.09
            ax_dim = fig.add_axes([dim_x, panel_y0, dim_width, panel_h])
            ax_dim.set_facecolor("white")
            ax_dim.set_zorder(5)
            ax_dim.set_axisbelow(True)
            ax_dim.grid(axis="y", color="lightgrey", alpha=0.5, zorder=1)

            perf = hop2.groupby("dim")["transfer_test_balanced"].mean()
            test_ba = hop2.groupby("dim")["test_balanced"].mean().mean()
            rmsd_by_dim = hop2.groupby("dim")[rmsd_col2].mean()
            dims = sorted(hop2["dim"].unique())

            for seed, seed_df in hop2.groupby("seed"):
                seed_rmsd = seed_df.groupby("dim")[rmsd_col2].mean()
                ax_dim.plot(dims, [seed_rmsd[d] for d in dims], color=color_rmsd, alpha=0.1, linewidth=0.8, zorder=3)
                ax_dim.scatter(dims, [seed_rmsd[d] for d in dims], color=color_rmsd, alpha=0.15, marker="o", s=20, zorder=3)

            ax_dim.plot(dims, [rmsd_by_dim[d] for d in dims], color=color_rmsd, linewidth=2.5, zorder=5)
            ax_dim.scatter(dims, [rmsd_by_dim[d] for d in dims], color=color_rmsd, s=70, marker="o", zorder=5)
            ax_dim.scatter(best_dim, rmsd_by_dim[best_dim], color=color_rmsd, s=90, zorder=6, marker="o", edgecolors="black")
            ax_dim.axvline(best_dim, color="black", linestyle="--", linewidth=0.8, alpha=0.5)

            ax_dim.set_ylabel("Reconstruction Error (RMSD)", color=color_rmsd, size=FS_LABEL, labelpad=2)
            ax_dim.tick_params(axis="y", labelcolor=color_rmsd, labelsize=FS_TICK, pad=2)

            ax_dim.set_xticks(dims)
            if panel_idx == 0:
                ax_dim.set_xticklabels([])
                ax_dim.tick_params(axis="x", labelbottom=False)
            else:
                ax_dim.set_xticklabels([str(d) for d in dims], size=FS_TICK, rotation=90)
                ax_dim.set_xlabel("Dim", size=FS_LABEL, labelpad=2)
                ax_dim.tick_params(axis="x", labelsize=FS_TICK, pad=2)
            ax_dim.margins(x=0.05, y=0.1)

            ax_dim_rmsd = ax_dim.twinx()

            for seed, seed_df in hop2.groupby("seed"):
                seed_perf = seed_df.groupby("dim")["transfer_test_balanced"].mean()
                ax_dim_rmsd.plot(dims, [seed_perf[d] for d in dims], color=color_ba, alpha=0.1, linewidth=0.8, zorder=4)
                ax_dim_rmsd.scatter(dims, [seed_perf[d] for d in dims], color=color_ba, alpha=0.15, marker="D", s=20, zorder=4)

            ax_dim_rmsd.plot(dims, [perf[d] for d in dims], color=color_ba, linewidth=2.5, zorder=6)
            ax_dim_rmsd.scatter(dims, [perf[d] for d in dims], color=color_ba, s=70, marker="D", zorder=6)
            ax_dim_rmsd.scatter(best_dim, perf[best_dim], color=color_ba, s=90, zorder=7, marker="D", edgecolors="black")
            ax_dim_rmsd.axhline(y=test_ba, color=color_ba, linestyle="--", linewidth=1.5, zorder=2)
            ax_dim_rmsd.set_ylabel("Subtype Recognition (Mean BA)", color=color_ba, size=FS_LABEL, labelpad=2)
            ax_dim_rmsd.tick_params(axis="y", labelcolor=color_ba, labelsize=FS_TICK, pad=2)

            dim_axes_ba.append(ax_dim)
            dim_axes_rmsd.append(ax_dim_rmsd)

        ba_lims = [ax.get_ylim() for ax in dim_axes_ba]
        for ax in dim_axes_ba:
            ax.set_ylim(min(l[0] for l in ba_lims), max(l[1] for l in ba_lims))

        rmsd_lims = [ax.get_ylim() for ax in dim_axes_rmsd]
        for ax in dim_axes_rmsd:
            ax.set_ylim(min(l[0] for l in rmsd_lims), max(l[1] for l in rmsd_lims))

        fig.align_ylabels([ax_b_f1, ax_b_rmsd, ax_a_f1, ax_a_rmsd])

        outfile_save(fig, outfile)

    return fig

def main():
    args = get_args()
    dims = args.dims
    resultsdir = args.resultsdir
    directresultsdir = args.directresultsdir
    transformdim = args.transformdim

    transform_a_hop1, transform_a_hop2, transform_a_direct, transform_b_hop1, transform_b_hop2, transform_b_direct, best_dim_a, best_dim_b = prepare_data_41(dims=dims, resultsdir=resultsdir, transformdim=transformdim, directresultsdir=directresultsdir)

    if args.savestats:
        save_stats_41(transform_a_hop1, transform_a_hop2, transform_a_direct, transform_b_hop1, transform_b_hop2, transform_b_direct, best_dim_a, best_dim_b)

    fig = create_figure_41(
        transform_a_hop1,
        transform_a_hop2,
        transform_a_direct,
        transform_b_hop1,
        transform_b_hop2,
        transform_b_direct,
        best_dim_a,
        best_dim_b,
        outfile = args.outfile)

    return fig

if __name__ == "__main__":
    main()
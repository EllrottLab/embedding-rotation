#!/usr/bin/env python3

import numpy as np
import sys
import os
import pandas as pd
np.random.seed(123)
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import notebooks.common as common
import notebooks.cross_cohort_prediction as cross_cohort_prediction
from sklearn.preprocessing import StandardScaler
import torch
import argparse
import matplotlib.pyplot as plt
import umap

color_map = {'LumA': '#5F8BFB', 'LumB': '#DC1274', 'Basal': '#E76617', 'Her2': '#F3A808'}
subtypes_order = ['LumA', 'LumB', 'Basal', 'Her2']


def get_args():
    parser = argparse.ArgumentParser(description="Creates a 2x3 UMAP grid: rows=Metabric-space/TCGA-space, cols=true/part1-pred/part2-pred.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Dimension to use for the panel plot (default = 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Directory where the built models live (default = ../models/allmodels)")
    parser.add_argument("-c", "--count", default=None, help="Number of Anchors to Use for Alignment (default = None -> All Genes).")
    parser.add_argument("-o", "--outfile", default="./fig32_umap_alignment.svg", help="Path to save the figure. (None -> No Save)")
    return parser.parse_args()


def _scatter(ax, coords, labels, title, xlim, ylim, ba=None, n=None, alpha=1.0):
    labels_arr = np.array(labels)
    handles = []
    for subtype in subtypes_order:
        mask = labels_arr == subtype
        sc = ax.scatter(coords[mask, 0], coords[mask, 1], label=subtype, s=3,
                        alpha=alpha, color=color_map[subtype], zorder=2)
        handles.append(sc)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=14, pad=6)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, color="lightgray", linewidth=0.5, zorder=0)

    box = dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75, lw=0)
    if ba is not None:
        ax.text(0.03, 0.03, f"BA={ba:.3f}", transform=ax.transAxes,
                fontsize=9, va="bottom", ha="left", bbox=box)
    if n is not None:
        ax.text(0.97, 0.03, f"n={n}", transform=ax.transAxes,
                fontsize=9, va="bottom", ha="right", bbox=box)

    # Color-coded per-class counts below the axes
    for idx, subtype in enumerate(subtypes_order):
        count = int(np.sum(labels_arr == subtype))
        x_frac = (idx + 0.5) / len(subtypes_order)
        ax.text(x_frac, -0.08, f"{subtype}: {count}", transform=ax.transAxes,
                fontsize=8, color=color_map[subtype], ha="center", va="top",
                clip_on=False)

    return handles


def create_figure32(dim: int, models_dir: str, count=None, outfile="./fig32_umap_alignment.svg"):
    """Creates a 2×3 UMAP grid figure as described in README.md 3.2.

    Rows: Metabric-space (top) | TCGA-space (bottom)
    Cols: True labels | Source rotated, target RF | Target embedded, rotated-source RF
    """
    data = cross_cohort_prediction.load_cohort_data(dim=dim, models_dir=models_dir)

    mbSamples   = data["mbSamples"]
    tcgaSamples = data["tcgaSamples"]
    mbEncoded   = data["mbEncoded"]
    tcgaEncoded = data["tcgaEncoded"]
    mbSubtypes  = data["mbSubtypes"]
    tcgaSubtypes = data["tcgaSubtypes"]
    alignMB = data["alignMB"]

    if count is None:
        count = len(alignMB)
    try:
        count = int(count)
    except (ValueError, TypeError):
        raise TypeError("Count (-c) must be an integer or None.")

    pred_mt, target_mt, stats_mt, emb_mt = cross_cohort_prediction.generate_predictions(
        "meta>tcga", data, num_anchors=count)
    pred_tm, target_tm, stats_tm, emb_tm = cross_cohort_prediction.generate_predictions(
        "tcga>meta", data, num_anchors=count)

    mb_arr   = np.array(mbEncoded.loc[mbSamples])
    tcga_arr = np.array(tcgaEncoded.loc[tcgaSamples])

    scaler_mb   = StandardScaler().fit(mb_arr)
    reducer_mb  = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_mb.transform(mb_arr))
    scaler_tcga  = StandardScaler().fit(tcga_arr)
    reducer_tcga = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_tcga.transform(tcga_arr))

    # Projections
    r_mb_true    = reducer_mb.transform(scaler_mb.transform(mb_arr))
    r_tcga_true  = reducer_tcga.transform(scaler_tcga.transform(tcga_arr))
    r_mb_rot     = reducer_mb.transform(scaler_mb.transform(np.array(emb_tm["sourceRotated"])))
    r_tcga_rot   = reducer_tcga.transform(scaler_tcga.transform(np.array(emb_mt["sourceRotated"])))

    def _lim(a, b):
        pts = np.vstack([a, b])
        return (pts[:, 0].min() - 1, pts[:, 0].max() + 1), \
               (pts[:, 1].min() - 1, pts[:, 1].max() + 1)

    mb_xlim,   mb_ylim   = _lim(r_mb_true,   r_mb_rot)
    tcga_xlim, tcga_ylim = _lim(r_tcga_true, r_tcga_rot)

    n_mb   = stats_tm["n_target"]
    n_tcga = stats_mt["n_target"]

    # 2 rows × 3 cols: row=space, col=coloring scheme; sharey='row' so panels align when touching
    fig, axes = plt.subplots(2, 3, figsize=(11, 9), sharey='row')

    # --- Row 0: Metabric space ---
    legend_handles = _scatter(
        axes[0, 0], r_mb_true, mbSubtypes[mbSamples].values,
        "Meta  |  True", mb_xlim, mb_ylim,
        ba=stats_tm["benchmark_ba_emb"], n=n_mb)

    _scatter(axes[0, 1], r_mb_rot, pred_tm["Embedded"].values,
             "TCGA→Meta  |  RF(Meta)", mb_xlim, mb_ylim,
             ba=stats_tm["row2_ba"], n=stats_tm["n_source"])

    _scatter(axes[0, 2], r_mb_true, target_tm["Rotated"].values,
             "Meta  |  RF(TCGA→Meta)", mb_xlim, mb_ylim,
             ba=stats_tm["row3_ba"], n=n_mb)

    # --- Row 1: TCGA space ---
    _scatter(axes[1, 0], r_tcga_true, tcgaSubtypes[tcgaSamples].values,
             "TCGA  |  True", tcga_xlim, tcga_ylim,
             ba=stats_mt["benchmark_ba_emb"], n=n_tcga)

    _scatter(axes[1, 1], r_tcga_rot, pred_mt["Embedded"].values,
             "Meta→TCGA  |  RF(TCGA)", tcga_xlim, tcga_ylim,
             ba=stats_mt["row2_ba"], n=stats_mt["n_source"])

    _scatter(axes[1, 2], r_tcga_true, target_mt["Rotated"].values,
             "TCGA  |  RF(Meta→TCGA)", tcga_xlim, tcga_ylim,
             ba=stats_mt["row3_ba"], n=n_tcga)

    # Panels touch horizontally — remove tick labels AND marks on right two columns
    for row in range(2):
        for col in range(1, 3):
            axes[row, col].tick_params(labelleft=False, left=False)

    fig.legend(legend_handles, subtypes_order, loc="lower center", ncol=4,
               markerscale=4, fontsize=11, frameon=True, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.96, bottom=0.15,
                        hspace=0.20, wspace=0.0)

    if outfile:
        fig.savefig(outfile, format="svg", bbox_inches="tight", dpi=300)
        print(f"Saved Figure 3.2 to {outfile}")

    return fig


def main():
    args = get_args()
    return create_figure32(dim=args.dim, count=args.count, models_dir=args.models_dir, outfile=args.outfile)


if __name__ == "__main__":
    main()
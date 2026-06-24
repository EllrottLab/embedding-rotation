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
cohort_colors = {'TCGA': '#E53935', 'MetaBric': "#0F9C8E"}

def get_args():
    parser = argparse.ArgumentParser(description="Creates a 2x3 UMAP grid: rows=Metabric-space/TCGA-space, cols=true/part1-pred/part2-pred.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Dimension to use for the panel plot (default = 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Directory where the built models live (default = ../models/allmodels)")
    parser.add_argument("-c", "--count", default=None, help="Number of Anchors to Use for Alignment (default = None -> All Genes).")
    parser.add_argument("-o", "--outfile", default="./fig32_umap_alignment.svg", help="Path to save the figure. (None -> No Save)")
    return parser.parse_args()

def umap_scatter(ax, coords, labels, title, xlim, ylim, ba=None, n=None, alpha=1.0,
                 label_order=None, cmap=None, show_counts=True):
    label_order = label_order if label_order is not None else subtypes_order
    cmap = cmap if cmap is not None else color_map
    labels_arr = np.array(labels)
    handles = []
    for subtype in label_order:
        mask = labels_arr == subtype
        if mask.any():
            sc = ax.scatter(coords[mask, 0], coords[mask, 1], label=subtype, s=3,
                            alpha=alpha, color=cmap[subtype], zorder=2)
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

    if show_counts:
        for idx, subtype in enumerate(label_order):
            count = int(np.sum(labels_arr == subtype))
            ax.text((idx + 0.5) / len(label_order), -0.08, f"{subtype}: {count}",
                    transform=ax.transAxes, fontsize=8, color=cmap[subtype],
                    ha="center", va="top", clip_on=False)

    return handles

def _scatter_cohort(ax, coords, cohort_labels, title, overlay_order=('TCGA', 'MetaBric')):
    """overlay_order: last cohort in the tuple is drawn on top."""
    handles = []
    for cohort in overlay_order:
        mask = np.array(cohort_labels) == cohort
        sc = ax.scatter(coords[mask, 0], coords[mask, 1], label=cohort, s=3,
                        alpha=0.3, color=cohort_colors[cohort], zorder=2)
        handles.append(sc)
    ax.set_title(title, fontsize=14, pad=6)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, color="lightgray", linewidth=0.5, zorder=0)
    return handles

def create_figure32(dim: int, models_dir: str, count=None, outfile="./fig32_umap_alignment.svg"):
    """Creates a 3x3 UMAP visualizing transforms."""
    data = cross_cohort_prediction.load_cohort_data(dim=dim, models_dir=models_dir, brca = True)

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

    rot_meta_in_tcga = np.array(emb_mt["sourceRotated"])
    rot_tcga_in_mb   = np.array(emb_tm["sourceRotated"])

    combined_raw = np.vstack([tcga_arr, mb_arr])
    scaler_joint = StandardScaler().fit(combined_raw)
    reducer_joint = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_joint.transform(combined_raw))

    j_raw_coords = reducer_joint.transform(scaler_joint.transform(combined_raw))
    j_raw_labels = ['TCGA'] * len(tcga_arr) + ['MetaBric'] * len(mb_arr)

    j_mt_coords  = reducer_joint.transform(scaler_joint.transform(np.vstack([tcga_arr, rot_meta_in_tcga])))
    j_mt_labels  = ['TCGA'] * len(tcga_arr) + ['MetaBric'] * len(rot_meta_in_tcga)

    j_tm_coords  = reducer_joint.transform(scaler_joint.transform(np.vstack([rot_tcga_in_mb, mb_arr])))
    j_tm_labels  = ['TCGA'] * len(rot_tcga_in_mb) + ['MetaBric'] * len(mb_arr)

    fig, axes = plt.subplots(3, 3, figsize=(11, 13), sharey='row')

    # MetaBric
    legend_handles = umap_scatter(
        axes[0, 0], r_mb_true, mbSubtypes[mbSamples].values,
        "MetaBric", mb_xlim, mb_ylim,
        ba=stats_tm["benchmark_ba_emb"], n=n_mb)

    umap_scatter(axes[0, 1], r_mb_rot, pred_tm["Embedded"].values,
             "TCGA→Meta Input, Meta Cls", mb_xlim, mb_ylim,
             ba=stats_tm["row2_ba"], n=stats_tm["n_source"])

    umap_scatter(axes[0, 2], r_mb_true, target_tm["Rotated"].values,
             "Meta Input, TCGA→Meta Cls", mb_xlim, mb_ylim,
             ba=stats_tm["row3_ba"], n=n_mb)

    # TCGA
    umap_scatter(axes[1, 0], r_tcga_true, tcgaSubtypes[tcgaSamples].values,
             "TCGA", tcga_xlim, tcga_ylim,
             ba=stats_mt["benchmark_ba_emb"], n=n_tcga)

    umap_scatter(axes[1, 1], r_tcga_rot, pred_mt["Embedded"].values,
             "Meta→TCGA Input, TCGA Cls", tcga_xlim, tcga_ylim,
             ba=stats_mt["row2_ba"], n=stats_mt["n_source"])

    umap_scatter(axes[1, 2], r_tcga_true, target_mt["Rotated"].values,
             "TCGA Input, Meta→TCGA Cls", tcga_xlim, tcga_ylim,
             ba=stats_mt["row3_ba"], n=n_tcga)

    all_j = np.vstack([j_raw_coords, j_mt_coords, j_tm_coords]) # Joint
    j_xlim = (all_j[:, 0].min() - 1, all_j[:, 0].max() + 1)
    j_ylim = (all_j[:, 1].min() - 1, all_j[:, 1].max() + 1)

    cohort_handles = _scatter_cohort(axes[2, 0], j_raw_coords, j_raw_labels, "TCGA & MetaBric")
    _scatter_cohort(axes[2, 1], j_tm_coords, j_tm_labels, "TCGA→Meta", overlay_order=("MetaBric", "TCGA"))  # TCGA (from) on top
    _scatter_cohort(axes[2, 2], j_mt_coords, j_mt_labels, "Meta→TCGA", overlay_order=("TCGA", "MetaBric"))  # MetaBric (from) on top
    for col in range(3):
        axes[2, col].set_xlim(*j_xlim)
        axes[2, col].set_ylim(*j_ylim)

    for row in range(3): # Panels touch horizontally — remove tick labels AND marks on right
        for col in range(1, 3):
            axes[row, col].tick_params(labelleft=False, left=False)

    from matplotlib.lines import Line2D
    mk = lambda c: Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8)
    leg1 = fig.legend([mk(color_map[s]) for s in subtypes_order], subtypes_order,
                      title="Subtype", loc="lower left", bbox_to_anchor=(0.05, 0.0), fontsize=11)
    leg2 = fig.legend([mk(cohort_colors[c]) for c in ["TCGA", "MetaBric"]], ["TCGA", "MetaBric"],
                      title="Cohort", loc="lower right", bbox_to_anchor=(0.95, 0.0), fontsize=11)
    fig.add_artist(leg1)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.96, bottom=0.18,
                        hspace=0.25, wspace=0.0)

    if outfile:
        fig.savefig(outfile, format="svg", bbox_inches="tight", dpi=300)
        print(f"Saved Figure 3.2 to {outfile}")

    return fig

def main():
    args = get_args()
    return create_figure32(dim=args.dim, count=args.count, models_dir=args.models_dir, outfile=args.outfile)

if __name__ == "__main__":
    main()
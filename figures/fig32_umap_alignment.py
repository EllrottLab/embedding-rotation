#!/usr/bin/env python3

import numpy as np
import sys
import os
np.random.seed(123)
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
from common import outfile_save
import scripts.cross_cohort_prediction as cross_cohort_prediction
from sklearn.preprocessing import StandardScaler
import argparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import umap

color_map = {'LumA': '#5F8BFB', 'LumB': '#DC1274', 'Basal': '#E76617', 'Her2': '#F3A808'}
subtypes_order = ['LumA', 'LumB', 'Basal', 'Her2']
cohort_colors = {'TCGA': '#E53935', 'METABRIC': "#0F9C8E"}

def get_args():
    parser = argparse.ArgumentParser(description="Creates a 3x2 UMAP grid: rows=TCGA/METABRIC/Joint, cols=source/transform.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Dimension to use for the panel plot (default = 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Directory where the built models live (default = ../models/allmodels)")
    parser.add_argument("-c", "--count", default=None, help="Number of Anchors to Use for Alignment (default = None -> All Genes).")
    parser.add_argument("-o", "--outfile", default="./fig32_umap_alignment.svg", help="Path to save the figure. (None -> No Save)")
    return parser.parse_args()

def umap_scatter(ax, 
                 coords, 
                 labels, 
                 title, 
                 xlim, 
                 ylim, 
                 ba=None, 
                 alpha=1.0,
                 label_order=None, 
                 cmap=None, 
                 title_pad=18): # lots of args
    
    label_order = label_order if label_order is not None else subtypes_order
    cmap = cmap if cmap is not None else color_map
    labels_arr = np.array(labels)
    handles = []
    for subtype in label_order:
        mask = labels_arr == subtype
        if mask.any():
            sc = ax.scatter(coords[mask, 0], coords[mask, 1], label=subtype, s=4,
                            alpha=alpha, color=cmap[subtype], zorder=2, linewidths=0)
            handles.append(sc)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal', adjustable='box') # True UMAP geometry, not stretched to fill the panel
    ax.set_title(title, fontsize=12, pad=title_pad)
    if ba is not None:
        ax.text(0.5, 1.02, f"BA={ba:.3f}", transform=ax.transAxes,
                fontsize=9, va="bottom", ha="center", color="black")
    ax.tick_params(axis="both", labelsize=12)
    #ax.grid(True, color="lightgray", linewidth=0.5, zorder=0)

    return handles

def scatter_cohort(ax, coords, cohort_labels, title, overlay_order=('TCGA', 'METABRIC'), title_pad=6, alpha=0.3, linewidths=0, title_x=0.5):
    """overlay_order: last cohort in the tuple is drawn on top."""
    handles = []
    for cohort in overlay_order:
        mask = np.array(cohort_labels) == cohort
        sc = ax.scatter(coords[mask, 0], coords[mask, 1], label=cohort, s=4,
                        alpha=alpha, color=cohort_colors[cohort], zorder=2, linewidths=linewidths)
        handles.append(sc)
    ax.set_title(title, fontsize=12, pad=title_pad, x=title_x)
    ax.tick_params(axis="both", labelsize=12)
    #ax.grid(True, color="lightgray", linewidth=0.5, zorder=0)
    return handles

def create_figure32(dim: int, models_dir: str, count=None, outfile="./fig32_umap_alignment.svg"):
    """Creates a 3x2 UMAP grid visualizing transforms: rows=TCGA/METABRIC/Joint, cols=source/transform."""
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

    def lim_calc(a, b):
        pts = np.vstack([a, b])
        return (pts[:, 0].min() - 1, pts[:, 0].max() + 1), (pts[:, 1].min() - 1, pts[:, 1].max() + 1)

    mb_xlim,   mb_ylim   = lim_calc(r_mb_true,   r_mb_rot)
    tcga_xlim, tcga_ylim = lim_calc(r_tcga_true, r_tcga_rot)

    rot_meta_in_tcga = np.array(emb_mt["sourceRotated"])
    rot_tcga_in_mb   = np.array(emb_tm["sourceRotated"])

    combined_raw = np.vstack([tcga_arr, mb_arr])
    scaler_joint = StandardScaler().fit(combined_raw)
    reducer_joint = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_joint.transform(combined_raw))

    j_raw_coords = reducer_joint.transform(scaler_joint.transform(combined_raw))
    j_raw_labels = ['TCGA'] * len(tcga_arr) + ['METABRIC'] * len(mb_arr)
    j_mt_coords  = reducer_joint.transform(scaler_joint.transform(np.vstack([tcga_arr, rot_meta_in_tcga])))
    j_mt_labels  = ['TCGA'] * len(tcga_arr) + ['METABRIC'] * len(rot_meta_in_tcga)
    j_tm_coords  = reducer_joint.transform(scaler_joint.transform(np.vstack([rot_tcga_in_mb, mb_arr])))
    j_tm_labels  = ['TCGA'] * len(rot_tcga_in_mb) + ['METABRIC'] * len(mb_arr)

    fig = plt.figure(figsize=(8, 9.5))
    gs = fig.add_gridspec(3, 2, left=0.07, right=0.99, top=0.94, bottom=0.14, hspace=0.4, wspace=0.075, height_ratios=[1, 1, 0.45]) # Adjusting to clean this up

    ax_tcga_true = fig.add_subplot(gs[0, 0])
    ax_tcga_rot  = fig.add_subplot(gs[0, 1], sharey=ax_tcga_true)
    ax_mb_true = fig.add_subplot(gs[1, 0])
    ax_mb_rot  = fig.add_subplot(gs[1, 1], sharey=ax_mb_true)

    ax_joint_raw = fig.add_subplot(gs[2, 0])
    gs_joint_transform = gs[2, 1].subgridspec(1, 2, wspace=0.0)
    ax_joint_tm  = fig.add_subplot(gs_joint_transform[0, 0], sharey=ax_joint_raw)
    ax_joint_mt  = fig.add_subplot(gs_joint_transform[0, 1], sharey=ax_joint_raw)

    # METABRIC
    legend_handles = umap_scatter(
        ax_mb_true, r_mb_true, mbSubtypes[mbSamples].values,
        "METABRIC", mb_xlim, mb_ylim,
        ba=stats_tm["benchmark_ba_emb"])

    umap_scatter(ax_mb_rot, r_mb_rot, pred_tm["Embedded"].values,
             "TCGA to METABRIC, METABRIC Classifier", mb_xlim, mb_ylim,
             ba=stats_tm["row2_ba"])

    # TCGA
    umap_scatter(ax_tcga_true, r_tcga_true, tcgaSubtypes[tcgaSamples].values,
             "TCGA", tcga_xlim, tcga_ylim,
             ba=stats_mt["benchmark_ba_emb"])

    umap_scatter(ax_tcga_rot, r_tcga_rot, pred_mt["Embedded"].values,
             "METABRIC to TCGA, TCGA Classifier", tcga_xlim, tcga_ylim,
             ba=stats_mt["row2_ba"])

    all_j = np.vstack([j_raw_coords, j_mt_coords, j_tm_coords]) # Joint
    j_xlim = (all_j[:, 0].min() - 1, all_j[:, 0].max() + 1)
    j_ylim = (all_j[:, 1].min() - 1, all_j[:, 1].max() + 1)

    cohort_handles = scatter_cohort(ax_joint_raw, j_raw_coords, j_raw_labels, "TCGA & METABRIC Joint", alpha=1.0)
    scatter_cohort(ax_joint_tm, j_tm_coords, j_tm_labels, "TCGA to METABRIC", overlay_order=("METABRIC", "TCGA"), title_x=0.4)  # TCGA (from) on top
    scatter_cohort(ax_joint_mt, j_mt_coords, j_mt_labels, "METABRIC to TCGA", overlay_order=("TCGA", "METABRIC"), title_x=0.6)  # METABRIC (from) on top
    j_mid = (j_xlim[0] + j_xlim[1]) / 2
    ax_joint_raw.set_xlim(*j_xlim)
    ax_joint_tm.set_xlim(j_xlim[0], j_mid)
    ax_joint_mt.set_xlim(j_mid, j_xlim[1])
    for ax in (ax_joint_raw, ax_joint_tm, ax_joint_mt):
        ax.set_ylim(*j_ylim)
        ax.set_aspect('equal', adjustable='box') # True UMAP no stretch


    ax_joint_mt.tick_params(labelleft=False, left=False)
    fig.canvas.draw()

    row_pairs = [
        (ax_tcga_true, [ax_tcga_rot]),
        (ax_mb_true, [ax_mb_rot]),
        (ax_joint_raw, [ax_joint_tm, ax_joint_mt])]
    
    target_width = min(
        min(left.get_position().width, sum(r.get_position().width for r in rights))
        for left, rights in row_pairs)
    col_gap = 0.05
    col0_x0 = ax_tcga_true.get_position().x0  # shared left edge, so columns line up across rows

    for left, rights in row_pairs:
        pos = left.get_position()
        left.set_aspect('auto')
        left.set_position([col0_x0, pos.y0, target_width, pos.height], which='both')

        share = target_width / len(rights)
        x0 = col0_x0 + target_width + col_gap
        for r in rights:
            rpos = r.get_position()
            r.set_aspect('auto')
            r.set_position([x0, rpos.y0, share, rpos.height], which='both')
            x0 += share

    mk = lambda c: Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8)
    leg1 = fig.legend([mk(color_map[s]) for s in subtypes_order], subtypes_order,
                      title="Subtype", loc="lower left", bbox_to_anchor=(0.05, -0.16), fontsize=11)
    leg2 = fig.legend([mk(cohort_colors[c]) for c in ["TCGA", "METABRIC"]], ["TCGA", "METABRIC"],
                      title="Cohort", loc="lower right", bbox_to_anchor=(0.95, -0.09), fontsize=11)
    fig.add_artist(leg1)

    outfile_save(fig, outfile)
    return fig

def main():
    args = get_args()
    return create_figure32(dim=args.dim, count=args.count, models_dir=args.models_dir, outfile=args.outfile)

if __name__ == "__main__":
    main()
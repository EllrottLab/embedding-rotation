#!/usr/bin/env python

import numpy as np
import pandas as pd
import sys
import os
np.random.seed(123)
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
from common import outfile_save, outfile_arg, get_brca_subtype_colors, get_brca_subtype_order, get_plot_options
import scripts.cross_cohort_transform as cross_cohort_transform
from sklearn.preprocessing import StandardScaler
import argparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import umap


color_map = get_brca_subtype_colors()
subtypes_order = get_brca_subtype_order()
cohort_colors = {'TCGA': '#E53935', 'METABRIC': "#0F9C8E"} #Only used here

TITLE_GAP_IN = 0.35
LEFT_MARGIN_IN = 0.56
BOTTOM_MARGIN_IN = 0.4 
TEXT_COLOR = "black"
ZOOM_IN_FACTOR = 0.92  # shrink ~8%
LEGEND_PAD_IN = 0.05

def get_args():
    parser = argparse.ArgumentParser(description="Creates a 3x2 UMAP grid for cross cohort transform: rows=TCGA/METABRIC/Joint, cols=source/transform.")
    parser.add_argument("--dim-mt", type=int, default=512, help="Dimension for the META→TCGA row (default = 512).")
    parser.add_argument("--dim-tm", type=int, default=512, help="Dimension for the TCGA→META row (default = 512).")
    parser.add_argument("--dim-joint", type=int, default=512, help="Dimension for the joint row (default = 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Directory where the built models live (default = ../models/allmodels)")
    parser.add_argument("-c", "--count", default=400, help="Number of Anchors to Use for Alignment (default = 400).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_cohort_umap.svg", help="Path to save the figure, cross_cohort_sankey_<direction>.svg files are saved next to it (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the per-sample UMAP coordinates/labels and annotated BA values as TSV to ../benchmarking_stats (flag).")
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
                 cmap=None): # lots of args
    
    TEXT_COLOR = "black"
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
    ax.set_aspect('equal', adjustable='box') # True UMAP geometry, not stretched
    ax.set_title(title, loc='left')
    if ba is not None:
        ax.text(0.98, 0.02, f"BA={ba:.3f}", transform=ax.transAxes,
                fontsize=9, va="bottom", ha="right", color=TEXT_COLOR)
    #ax.grid(True, color="lightgray", linewidth=0.5, zorder=0)
    return handles

def scatter_cohort(ax, coords, cohort_labels, title, overlay_order=('TCGA', 'METABRIC'), alpha=0.3, linewidths=0):
    """overlay_order: last cohort in the tuple is drawn on top."""
    handles = []
    for cohort in overlay_order:
        mask = np.array(cohort_labels) == cohort
        sc = ax.scatter(coords[mask, 0], coords[mask, 1], label=cohort, s=4,
                        alpha=alpha, color=cohort_colors[cohort], zorder=2, linewidths=linewidths)
        if title:
            ax.set_title(title, loc='left')
    #ax.grid(True, color="lightgray", linewidth=0.5, zorder=0)
    return handles

def create_figure(dim_mt: int, dim_tm: int, dim_joint: int, models_dir: str, count=None, outfile="./svgs/cross_cohort_umap.svg", savestats=False):
    """Creates a 3x2 UMAP figure for cross cohort transformations"""
    data_mt = cross_cohort_transform.load_cohort_data(dim=dim_mt, models_dir=models_dir, brca=True)
    data_tm = cross_cohort_transform.load_cohort_data(dim=dim_tm, models_dir=models_dir, brca=True)
    data_joint = cross_cohort_transform.load_cohort_data(dim=dim_joint, models_dir=models_dir, brca=True)
    mbSamples = data_tm["mbSamples"]
    tcgaSamples = data_mt["tcgaSamples"]
    mbEncoded = data_tm["mbEncoded"]
    tcgaEncoded = data_mt["tcgaEncoded"]
    mbSubtypes = data_tm["mbSubtypes"]
    tcgaSubtypes = data_mt["tcgaSubtypes"]
    alignMB = data_mt["alignMB"]

    if count is None:
        count = len(alignMB)
    try:
        count = int(count)
    except (ValueError, TypeError):
        raise TypeError("Count (-c) must be an integer or None.")

    pred_mt, target_mt, stats_mt, emb_mt = cross_cohort_transform.generate_predictions("meta_to_tcga", data_mt, num_anchors=count)
    pred_tm, target_tm, stats_tm, emb_tm = cross_cohort_transform.generate_predictions("tcga_to_meta", data_tm, num_anchors=count)
    _, _, _, emb_mt_joint = cross_cohort_transform.generate_predictions("meta_to_tcga", data_joint, num_anchors=count)
    _, _, _, emb_tm_joint = cross_cohort_transform.generate_predictions("tcga_to_meta", data_joint, num_anchors=count)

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
        """Square data window so box shows a fully-zoomed, unstretched UMAP with no garbage whitespac"""
        pts = np.vstack([a, b])
        x_lo, x_hi = pts[:, 0].min() - 1, pts[:, 0].max() + 1
        y_lo, y_hi = pts[:, 1].min() - 1, pts[:, 1].max() + 1
        span = max(x_hi - x_lo, y_hi - y_lo) * ZOOM_IN_FACTOR
        x_mid, y_mid = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
        return (x_mid - span / 2, x_mid + span / 2), (y_mid - span / 2, y_mid + span / 2)

    mb_xlim,   mb_ylim   = lim_calc(r_mb_true,   r_mb_rot)
    tcga_xlim, tcga_ylim = lim_calc(r_tcga_true, r_tcga_rot)

    mb_arr_joint   = np.array(data_joint["mbEncoded"].loc[data_joint["mbSamples"]])
    tcga_arr_joint = np.array(data_joint["tcgaEncoded"].loc[data_joint["tcgaSamples"]])
    rot_meta_in_tcga = np.array(emb_mt_joint["sourceRotated"])
    rot_tcga_in_mb   = np.array(emb_tm_joint["sourceRotated"])

    combined_raw = np.vstack([tcga_arr_joint, mb_arr_joint])
    scaler_joint = StandardScaler().fit(combined_raw)
    reducer_joint = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_joint.transform(combined_raw))
    j_raw_coords = reducer_joint.transform(scaler_joint.transform(combined_raw))
    j_raw_labels = ['TCGA'] * len(tcga_arr_joint) + ['METABRIC'] * len(mb_arr_joint)
    j_mt_coords  = reducer_joint.transform(scaler_joint.transform(np.vstack([tcga_arr_joint, rot_meta_in_tcga])))
    j_mt_labels  = ['TCGA'] * len(tcga_arr_joint) + ['METABRIC'] * len(rot_meta_in_tcga)
    j_tm_coords  = reducer_joint.transform(scaler_joint.transform(np.vstack([rot_tcga_in_mb, mb_arr_joint])))
    j_tm_labels  = ['TCGA'] * len(rot_tcga_in_mb) + ['METABRIC'] * len(mb_arr_joint)

    all_j = np.vstack([j_raw_coords, j_mt_coords, j_tm_coords])
    j_xlim = (all_j[:, 0].min() - 1, all_j[:, 0].max() + 1)
    j_ylim = (all_j[:, 1].min() - 1, all_j[:, 1].max() + 1)

    if savestats:
        os.makedirs("../benchmarking_stats", exist_ok=True)
        panels = [
            ("tcga_true", r_tcga_true, tcgaSubtypes[tcgaSamples].values),
            ("tcga_rot", r_tcga_rot, pred_mt["nodecode"].values),
            ("meta_true", r_mb_true, mbSubtypes[mbSamples].values),
            ("meta_rot", r_mb_rot, pred_tm["nodecode"].values),
            ("joint_raw", j_raw_coords, j_raw_labels),
            ("joint_tm", j_tm_coords, j_tm_labels),
            ("joint_mt", j_mt_coords, j_mt_labels)]
        coords_df = pd.concat([
            pd.DataFrame({"panel": name, "x": coords[:, 0], "y": coords[:, 1], "label": np.array(labels)})
            for name, coords, labels in panels], ignore_index=True)
        coords_df.to_csv("../benchmarking_stats/cross_cohort_umap_coords.tsv", sep="\t", index=False)
        print("Saved ../benchmarking_stats/cross_cohort_umap_coords.tsv")

        # n = samples in the panel's cohort (target for true/gene_ceiling, source for rot/decoded); the true and gene_ceiling BAs are scored on a 20% holdout of it
        ba_df = pd.DataFrame([
            {"panel": "meta_true", "ba": stats_tm["benchmark_ba_nodecode"], "n": stats_tm["n_target"]},
            {"panel": "meta_rot", "ba": stats_tm["nodecode_ba"], "n": stats_tm["n_source"]},
            {"panel": "meta_decoded", "ba": stats_tm["decoded_ba"], "n": stats_tm["n_source"]},
            {"panel": "meta_gene_ceiling", "ba": stats_tm["benchmark_ba"], "n": stats_tm["n_target"]},
            {"panel": "tcga_true", "ba": stats_mt["benchmark_ba_nodecode"], "n": stats_mt["n_target"]},
            {"panel": "tcga_rot", "ba": stats_mt["nodecode_ba"], "n": stats_mt["n_source"]},
            {"panel": "tcga_decoded", "ba": stats_mt["decoded_ba"], "n": stats_mt["n_source"]},
            {"panel": "tcga_gene_ceiling", "ba": stats_mt["benchmark_ba"], "n": stats_mt["n_target"]}])
        ba_df.to_csv("../benchmarking_stats/cross_cohort_umap_ba.tsv", sep="\t", index=False)
        print("Saved ../benchmarking_stats/cross_cohort_umap_ba.tsv")

    opts = get_plot_options()
    COL_GAP_IN = opts["thirdwidth_gap"]
    side = opts["thirdwidth"]
    half = side / 2

    j_x_span = j_xlim[1] - j_xlim[0]
    j_y_span = j_ylim[1] - j_ylim[0]
    joint_row_h = side * (j_y_span / j_x_span)  #no stretch

    left_margin = LEFT_MARGIN_IN
    bottom_margin = BOTTOM_MARGIN_IN

    fig_h = bottom_margin + joint_row_h + TITLE_GAP_IN + side + TITLE_GAP_IN + side + TITLE_GAP_IN
    fig_w = left_margin + 3 * side + 2 * COL_GAP_IN

    fig = plt.figure(figsize=(fig_w, fig_h))

    def add_ax(x0, y0, w, h):
        return fig.add_axes([x0 / fig_w, y0 / fig_h, w / fig_w, h / fig_h])

    ab_y0 = fig_h - TITLE_GAP_IN - side
    ax_tcga_true = add_ax(left_margin, ab_y0, side, side)
    ax_tcga_rot  = add_ax(left_margin + side + COL_GAP_IN, ab_y0, side, side)

    cd_y0 = ab_y0 - TITLE_GAP_IN - side
    ax_mb_true = add_ax(left_margin, cd_y0, side, side)
    ax_mb_rot  = add_ax(left_margin + side + COL_GAP_IN, cd_y0, side, side)

    efg_y0 = bottom_margin
    ax_joint_raw = add_ax(left_margin, efg_y0, side, joint_row_h)
    ax_joint_tm  = add_ax(left_margin + side + COL_GAP_IN, efg_y0, half, joint_row_h)
    ax_joint_mt  = add_ax(left_margin + side + COL_GAP_IN + half, efg_y0, half, joint_row_h)
    ax_legend    = add_ax(left_margin + 2 * side + 2 * COL_GAP_IN, efg_y0, side, joint_row_h)  # width shrunk to content below

    umap_scatter(ax_mb_true, r_mb_true, mbSubtypes[mbSamples].values,"Metabric", mb_xlim, mb_ylim,ba=stats_tm["benchmark_ba_nodecode"])
    umap_scatter(ax_mb_rot, r_mb_rot, pred_tm["nodecode"].values,"TCGA Aligned to Metabric", mb_xlim, mb_ylim,ba=stats_tm["nodecode_ba"])

    umap_scatter(ax_tcga_true, r_tcga_true, tcgaSubtypes[tcgaSamples].values, "TCGA", tcga_xlim, tcga_ylim, ba=stats_mt["benchmark_ba_nodecode"])
    umap_scatter(ax_tcga_rot, r_tcga_rot, pred_mt["nodecode"].values, "Metabric Aligned to TCGA", tcga_xlim, tcga_ylim, ba=stats_mt["nodecode_ba"])

    scatter_cohort(ax_joint_raw, j_raw_coords, j_raw_labels, "TCGA and Metabric Joint", alpha=1.0)
    scatter_cohort(ax_joint_tm, j_tm_coords, j_tm_labels, None, overlay_order=("METABRIC", "TCGA"))
    scatter_cohort(ax_joint_mt, j_mt_coords, j_mt_labels, None, overlay_order=("TCGA", "METABRIC"))

    j_mid = (j_xlim[0] + j_xlim[1]) / 2
    ax_joint_raw.set_xlim(*j_xlim)
    ax_joint_tm.set_xlim(j_xlim[0], j_mid)
    ax_joint_mt.set_xlim(j_mid, j_xlim[1])
    for ax in (ax_joint_raw, ax_joint_tm, ax_joint_mt):
        ax.set_ylim(*j_ylim)
        ax.set_aspect('equal', adjustable='box')

    fig.canvas.draw()
    title_disp_xy = ax_joint_raw.title.get_transform().transform(ax_joint_raw.title.get_position())
    tm_mt_title_y = fig.transFigure.inverted().transform(title_disp_xy)[1]
    tm_mt_left_x = (left_margin + side + COL_GAP_IN) / fig_w
    fig.text(tm_mt_left_x, tm_mt_title_y, "TCGA and Metabric Aligned", ha="left", va="baseline",
              fontsize=plt.rcParams["axes.titlesize"])

    j_raw_labels_arr = np.array(j_raw_labels)
    mb_pts = j_raw_coords[j_raw_labels_arr == 'METABRIC']
    tcga_pts = j_raw_coords[j_raw_labels_arr == 'TCGA']
    mb_anchor = mb_pts[np.argmax(mb_pts[:, 0])]                     # right-most METABRIC point
    tcga_anchor = tcga_pts[np.argmin(tcga_pts[:, 0] + tcga_pts[:, 1])]  # lower-left-most TCGA point
    x_span = j_xlim[1] - j_xlim[0]
    y_span = j_ylim[1] - j_ylim[0]

    ax_joint_mt.tick_params(labelleft=False, left=False)

    for ax in (ax_tcga_true, ax_tcga_rot, ax_mb_true, ax_mb_rot,ax_joint_raw, ax_joint_tm, ax_joint_mt):
        ax.set_xticks([])
        ax.set_yticks([])

    ax_legend.set_xticks([])
    ax_legend.set_yticks([])
    for spine in ax_legend.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("black")

    mk = lambda c: Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=c, markeredgewidth=0, markersize=5)
    leg_kwargs = dict(fontsize=8, frameon=False, borderaxespad=0, handletextpad=0.4, labelspacing=0.4)
    leg1 = ax_legend.legend([mk(color_map[s]) for s in subtypes_order], subtypes_order,title="BRCA Subtype", loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=0.5, **leg_kwargs)
    leg1.get_title().set_fontweight('normal')
    leg1.get_title().set_fontsize(9)

    ax_legend.add_artist(leg1)
    leg2 = ax_legend.legend([mk(cohort_colors[c]) for c in ["TCGA", "METABRIC"]], ["TCGA", "Metabric"],title="Cohort", loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, columnspacing=0.5, **leg_kwargs)
    leg2.get_title().set_fontweight('normal')
    leg2.get_title().set_fontsize(9)

    # Shrink ax_legend down to just what leg1/leg2 need,
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_right_px = max(leg1.get_window_extent(renderer).x1, leg2.get_window_extent(renderer).x1)
    box_x0, box_y0, _, box_h = ax_legend.get_position().bounds
    legend_width_in = legend_right_px / fig.dpi - box_x0 * fig_w + LEGEND_PAD_IN
    ax_legend.set_position([box_x0, box_y0, legend_width_in / fig_w, box_h])
    
    outfile_save(fig, outfile)

    # Sankeys from this run's predictions so they match the UMAP. Local import, cross_cohort_sankey imports constants from this module
    import cross_cohort_sankey
    for direction, pred_df in [("meta_to_tcga", pred_mt), ("tcga_to_meta", pred_tm)]:
        sankey_outfile = os.path.join(os.path.dirname(outfile), f"cross_cohort_sankey_{direction}.svg") if outfile else None
        cross_cohort_sankey.create_figure(pred_df, outfile=sankey_outfile, transformation=direction, savestats=savestats)
    return fig

def main():
    args = get_args()
    return create_figure(dim_mt=args.dim_mt, dim_tm=args.dim_tm, dim_joint=args.dim_joint,
                         count=args.count, models_dir=args.models_dir, outfile=args.outfile, savestats=args.savestats)

if __name__ == "__main__":
    main()
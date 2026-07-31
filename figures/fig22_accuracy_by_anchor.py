#!/usr/bin/env python3

import argparse
import json
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
sys.path.append(os.path.abspath(".."))
from common import outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from learning curve scripts, formats data, and creates alignment learning curve figure (for anchors in procrustes alignment)")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from genesplit_alignment_learning_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig22_accuracy_by_anchor.svg", help="Path to save the figure or None to skip. (Ex: ../figures/svgs/fig22_accuracy_by_anchor.svg).")
    parser.add_argument("-d", "--dim", type=int, default=None, help="Latent dimension to focus plot on (default: None, no highlight).")
    parser.add_argument("-a", "--anchors", type=int, default=None, help="Anchor count to label on the focused dim's curve (requires --dim; default: None, no label).")
    parser.add_argument("-y", "--ylim", nargs=2, type=float, default=[0.375, 0.75], help="Y-axis limits as two floats, low high (default: 0.375 0.75).")
    parser.add_argument("--savestats", action="store_true", help="Save the stats output from prepare_data (default: No Save).")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: None, no title).")
    return parser.parse_args()

def load_learning_curve(jsonpath: str):
    '''Load a learning curve JSON of shape {"benchmark_ba": float, "data": {dim: {seed or "no-seed": [records]}}} into a flat DataFrame with the benchmark_ba reference value (or None if absent).'''
    with open(jsonpath) as f:
        doc = json.load(f)
    data = doc.get("data", doc)
    benchmark_ba = doc.get("benchmark_ba")
    rows = []
    for dim_val in data.values():
        for records in dim_val.values():
            rows.extend(records)
    df = pd.DataFrame(rows)
    if "rotation" in df.columns:
        df = df.drop(columns=["rotation"])
    return df, benchmark_ba

def get_rootname(jsonpath: str) -> str:
    return os.path.basename(jsonpath).split("_alignment_learning_curve")[0]

def prepare_data_22(jsonpath: str = "../results/gene_split/tcga_genesplit_alignment_learning_curve.json", savestats: bool = False, statpath = None):
    '''Prepares data for alignment learning curve plots by creating a df containing the mean BA for each dim by number of anchors and a df containing the overall mean BA by number of anchors.'''
    acc_by_anchor, benchmark_ba = load_learning_curve(jsonpath)
    acc_by_anchor = acc_by_anchor[acc_by_anchor['num_anchors'] != 'all']

    if 'seed' in acc_by_anchor.columns:
        acc_by_anchor = acc_by_anchor.groupby(['dim','num_anchors','seed'])['ba'].mean().reset_index()

    dim_mean_anchor = acc_by_anchor.groupby(['dim','num_anchors'])['ba'].agg(['mean','std','count']).reset_index()
    dim_mean_anchor['se'] = dim_mean_anchor['std'] / np.sqrt(dim_mean_anchor['count'])
    dim_mean_anchor.rename(columns={'dim':'Latent Dim'}, inplace=True)
    ovr_mean_anchor = acc_by_anchor.groupby(['num_anchors'])['ba'].agg(['mean','std','count']).reset_index()

    if savestats:
        if statpath is None:
            statpath = f"../benchmarking_stats/{get_rootname(jsonpath)}_accuracy_by_anchor.tsv"
        ovr_mean_anchor.to_csv(statpath, sep="\t", index=False)

    return dim_mean_anchor, ovr_mean_anchor, benchmark_ba

def create_figure(df, outfile = None, benchmark_ba: float = None, dim: int = None, anchors: int = None, ylim: list = [0.375, 0.75], title: str = None, ylabel_margin: float = None, plot_w: float = None, plot_h: float = None):
    '''Creates a subtype recognition by anchor count learning curve figure'''

    if "Latent Dim" not in df.columns:
        raise ValueError("Expects dim_mean_anchor, not ovr_mean_anchor.")

    opts = get_plot_options() # This plotting code is not very friendly...
    plot_w = plot_w if plot_w is not None else 3.5
    plot_h = plot_h if plot_h is not None else 2.5
    margin = ylabel_margin if ylabel_margin is not None else opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))
    dims_sorted = sorted(df['Latent Dim'].unique())

    category10 = sns.color_palette("tab10", 10)
    del category10[7]  # drop grey
    dim_colors = dict(zip(dims_sorted, category10[:len(dims_sorted)]))

    for dimi, g in df.groupby('Latent Dim'):
        alpha = 0.7 if dim is None else (1.0 if dimi == dim else 0.4) # If dim is provided, we adjust alpha to highlight chosen model
        line = ax.plot(g['num_anchors'], g['mean'], marker='o', markersize=4, linewidth=1, alpha=alpha, markeredgewidth=0, color=dim_colors[dimi], zorder=3)
        ax.fill_between(g['num_anchors'], g['mean'] - g['se'], g['mean'] + g['se'], color=line[0].get_color(), alpha=alpha / 3, edgecolor='none', zorder=3)

    ceiling_line = None
    if benchmark_ba is not None:
        ceiling_line = ax.axhline(y=benchmark_ba, color="black", linewidth=1.5, linestyle="--", alpha=0.5, zorder=1, label="Ceiling BA")

    anchor_line = None
    if anchors is not None:
        anchor_line = ax.axvline(x=anchors, color="black", linewidth=1.5, linestyle=":", alpha=0.5, zorder=1, label=f"{anchors} Anchors")
        ax.annotate(str(anchors), xy=(anchors, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -7), textcoords="offset points", ha="center", va="top",
                    fontsize=plt.rcParams["xtick.labelsize"])

    dim_handles = [Line2D([0], [0], color=color, marker='o', markersize=4, linewidth=1, label=str(dimi)) for dimi, color in dim_colors.items()]
    extra_handles = [h for h in (ceiling_line, anchor_line) if h is not None]
    blank = Line2D([0], [0], color='none', label=' ')


    half = -(-len(dim_handles) // 2)  # ceil
    dim_col1, dim_col2 = dim_handles[:half], dim_handles[half:]
    dim_col2 = dim_col2 + [blank] * (half - len(dim_col2))
    extra_col = extra_handles + [blank] * (half - len(extra_handles))
    legend_handles = [blank] + dim_col1 + [blank] + dim_col2 + [blank] + extra_col
    dim_col2_start = 1 + len(dim_col1) + 1

    ax.set_xlabel("Anchors for Procrustes")
    ax.set_ylabel("Subtype Recognition (Mean BA)")
    if title is not None:
        ax.set_title(title)

    ax.set_axisbelow(True)
    ax.grid(color="lightgrey")
    ax.set_xticks(range(200, 1000, 100), minor=True)
    ax.grid(True, which='minor', axis='x', color='lightgrey', linewidth=0.5)
    ax.set_ylim(ylim[0], ylim[1]) #0.75 if benchmark_ba is None else max(0.75, benchmark_ba + 0.05).. what?
    ax.set_xscale('log')
    x_min, x_max = df['num_anchors'].min(), df['num_anchors'].max()
    log_pad = (np.log10(x_max) - np.log10(x_min)) * 0.04 # Keeps off of plot edge
    ax.set_xlim(10 ** (np.log10(x_min) - log_pad), 10 ** (np.log10(x_max) + log_pad))
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, side="left")

    leg = fig.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(0.0, -0.80),
                      bbox_transform=ax.transAxes, ncol=3, frameon=True, edgecolor="black", facecolor="white",
                      borderaxespad=0)

    pad_canvas_for_legend(fig, base_w, base_h)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    header_bbox = leg.legend_handles[0].get_window_extent(renderer)
    dim_col2_texts = leg.get_texts()[dim_col2_start:dim_col2_start + len(dim_handles[half:])]
    dim_col2_text_x1 = max(t.get_window_extent(renderer).x1 for t in dim_col2_texts)
    header_x = fig.transFigure.inverted().transform(((header_bbox.x0 + dim_col2_text_x1) / 2, 0))[0]
    header_y = fig.transFigure.inverted().transform((0, (header_bbox.y0 + header_bbox.y1) / 2))[1]
    fig.text(header_x, header_y, "Latent Dim", ha="center", va="center",
             fontsize=plt.rcParams["legend.fontsize"], fontweight="normal", color="black", zorder=leg.get_zorder() + 1)

    outfile_save(fig, outfile, bbox_inches=None)
    return fig

def main():
    args = get_args()
    dim_mean_anchor, ovr_mean_anchor, benchmark_ba = prepare_data_22(jsonpath=args.jsonpath, savestats=args.savestats)
    df = dim_mean_anchor
    create_figure(df, outfile=args.outfile, benchmark_ba=benchmark_ba, dim=args.dim, anchors=args.anchors, ylim=args.ylim, title=args.title)

if __name__ == "__main__":
    main()
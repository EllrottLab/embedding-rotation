#!/usr/bin/env python

import argparse
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.append(os.path.abspath(".."))
from common import outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin

def get_args():
    parser = argparse.ArgumentParser(description="Plots cumulative variance explained (standard PCA on each modality's full embedded space, pca_variance.{dim}.tsv) by component rank, one line per modality.")
    parser.add_argument("-i", "--resultsdir", type=str, default="../results/cross_modality", help="Directory containing pca_variance.{dim}.tsv (default: ../results/cross_modality).")
    parser.add_argument("-d", "--dim", type=int, default=256, help="Latent dimension to plot (default: 256).")
    parser.add_argument("-c", "--cutoff", type=float, default=0.8, help="Cumulative share cutoff (visual, no computational effect) (default: 0.8).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/modality_pca_curve.svg", help="Path to save the figure or None to skip. (Default: ../figures/svgs/modality_pca_curve.svg).")
    return parser.parse_args()

def prepare_data(resultsdir: str, dim: int):
    '''Computes cumulative variance-explained per modality from a standard (centered) PCA on that modality's full embedded space. Deterministic (no seeds/folds/anchors involved).'''
    df = pd.read_csv(os.path.join(resultsdir, f"pca_variance.{dim}.tsv"), sep="\t")
    df = df.sort_values(["modality", "component"])
    df = df.assign(cum_variance=df.groupby("modality")["variance_ratio"].transform("cumsum"))
    return df

def create_figure(df, outfile=None, cutoff=0.8, plot_w=None, plot_h=None, ylabel_margin=None):
    '''Creates a cumulative variance-explained-by-component figure, one line per modality.'''

    modalities = {
    "rna": "RNA",
    "meth": "Meth",
    "rppa": "RPPA"}

    opts = get_plot_options()
    plot_w = plot_w if plot_w is not None else 3.5
    plot_h = plot_h if plot_h is not None else 2.5
    margin = ylabel_margin if ylabel_margin is not None else opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))

    category10 = sns.color_palette("tab10", 10)
    del category10[7]  # drop grey from palette (matching)
    modalities_present = [m for m in modalities if m in df["modality"].unique()]
    modality_colors = dict(zip(modalities_present, category10[:len(modalities_present)]))

    max_component = df["component"].max()

    for modality in modalities_present:
        g = df[df["modality"] == modality]
        color = modality_colors[modality]
        ax.plot(g["component"], g["cum_variance"] * 100, linewidth=1, alpha=0.7, color=color, zorder=3, label=modalities[modality])

    ax.axhline(y=cutoff * 100, color="black", linewidth=1.5, linestyle="--", alpha=0.5, zorder=1, label=f"{cutoff:.0%} Cutoff")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Cumulative Variance Explained (%)")
    ax.set_axisbelow(True)
    ax.grid(color="lightgrey", alpha=0.5)
    ax.set_ylim(0, 105)
    ax.set_xlim(1 - max_component * 0.02, max_component * 1.02)
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, side="left")
    leg = fig.legend(loc='upper left', bbox_to_anchor=(0.0, -0.35), bbox_transform=ax.transAxes,ncol=2, frameon=True, edgecolor="black", facecolor="white", borderaxespad=0, title="Modality")
    pad_canvas_for_legend(fig, base_w, base_h)
    outfile_save(fig, outfile, bbox_inches=None)
    return fig

def main():
    args = get_args()
    df = prepare_data(args.resultsdir, args.dim)
    create_figure(df, outfile=args.outfile, cutoff=args.cutoff)

if __name__ == "__main__":
    main()

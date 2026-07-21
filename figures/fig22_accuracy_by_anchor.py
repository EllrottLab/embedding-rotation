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
from common import outfile_save

def get_args():
    parser = argparse.ArgumentParser(description="Add later")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from genesplit_alignment_learning_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--outfile", type=str, default=None, help="Path to save the figure or None to skip. Default: '../figures/fig22_accuracy_by_anchor.svg', or './fig31.svg' with --grid.")
    parser.add_argument("-d", "--dim", type=int, default=None, help="Latent dimension to focus plot on (default: None, no highlight).")
    parser.add_argument("-y", "--ylim", nargs=2, type=float, default=None, help="Y-axis limits as two floats, low high. Default: 0.375 0.75, or 0.4 0.84 with --grid.")
    parser.add_argument("--savestats", action="store_true", help="Save the stats output from prepare_data (default: No Save).")
    parser.add_argument("--grid", action="store_true", help="Produce the Figure 3.1 2x2 grid (TCGA<->METABRIC x All/BRCA) instead of the single-panel Figure 2.2 plot.")
    parser.add_argument("-r", "--resultsdir", type=str, default="../results/cross_cohort", help="(--grid) Directory containing <tcga>meta,meta>tcga>_alignment_learning_curve[_brca].json from metabric_alignment_learning_curve.py (default: ../results/cross_cohort).")
    parser.add_argument("--dims", nargs=4, type=int, default=[1024, 1024, 768, 128], help="(--grid) Per-panel highlight dims, in order: tcga-meta, tcga-meta-brca, meta-tcga, meta-tcga-brca (default: 1024 1024 768 128).")
    return parser.parse_args()

def load_learning_curve(jsonpath: str):
    '''Load a learning curve JSON of shape {"benchmark_ba": float, "data": {dim: {seed or "no-seed": [records]}}} into a flat DataFrame plus the benchmark_ba reference value (or None if absent).'''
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
    '''Prepares data for Figure 2.2 and 3.1 by creating a df containing the mean BA for each dim by number of anchors and a df containing the overall mean BA by number of anchors.'''
    acc_by_anchor, benchmark_ba = load_learning_curve(jsonpath)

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

def build_color_map(dfs):
    '''Builds a color mapping so shared legends/colors stay aligned across panels.'''
    all_dims = sorted(set().union(*(set(df['Latent Dim'].unique()) for df in dfs)))
    return dict(zip(all_dims, sns.color_palette("colorblind", n_colors=len(all_dims))))

def build_legend(dim_colors):
    '''Builds solid (alpha=1) legend handles so the legend stays readable.'''
    return [Line2D([0], [0], color=color, marker='o', markersize=4, linewidth=1, label=str(dimi))
            for dimi, color in dim_colors.items()]

def plot_panel(ax, df, dim_colors, dim, benchmark_ba=None, ylim=[0.375, 0.75], ylabel=None):
    '''Draws one accuracy-by-anchor learning curve onto ax. dim=None highlights nothing, so every Latent Dim is drawn at the same alpha instead of one highlightedd.'''
    for dimi, g in df.groupby('Latent Dim'):
        alpha = 0.7 if dim is None else (1.0 if dimi == dim else 0.4)
        line = ax.plot(g['num_anchors'], g['mean'], marker='o', markersize=4, linewidth=1, alpha=alpha, markeredgewidth=0, color=dim_colors[dimi])
        ax.fill_between(g['num_anchors'], g['mean'] - g['se'], g['mean'] + g['se'], color=line[0].get_color(), alpha=alpha / 3, edgecolor='none')

    if benchmark_ba is not None:
        ax.axhline(y=benchmark_ba, color="black", linewidth=1.5, linestyle="--", zorder=1)

    ax.set_xlabel("Anchors", size=14, labelpad=2)
    if ylabel:
        ax.set_ylabel(ylabel, size=14, labelpad=2)
    ax.tick_params(labelsize=12)
    ax.set_axisbelow(True)
    ax.grid(color="lightgrey")
    ax.set_xticks(range(200, 1000, 100), minor=True)
    ax.grid(True, which='minor', axis='x', color='lightgrey', linewidth=0.5)
    ax.set_ylim(ylim[0], ylim[1]) #0.75 if benchmark_ba is None else max(0.75, benchmark_ba + 0.05).. what?
    ax.set_xscale('log')

def create_figure(df, outfile = None, benchmark_ba: float = None, dim: int = None, ylim: list = [0.375, 0.75]):
    '''Creates a learning curve plot as described in README.md 2.2 and 3.1'''
    if "Latent Dim" not in df.columns:
        raise ValueError("Expects dim_mean_anchor, not ovr_mean_anchor.")

    fig, ax = plt.subplots(figsize=(8,5))
    dim_colors = build_color_map([df])
    plot_panel(ax, df, dim_colors, dim, benchmark_ba=benchmark_ba, ylim=ylim, ylabel="Subtype Recognition (Mean BA)")

    handles = build_legend(dim_colors)
    ax.legend(handles=handles, title='Latent Dim', loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=len(handles))
    fig.tight_layout()
    outfile_save(fig, outfile)
    return fig

def create_figure_grid(panels, row_labels, col_labels, ylim: list = [0.375, 0.75], outfile=None):
    '''Creates a 2x2 grid of accuracy-by-anchor panels. rows = alignment direction, cols = all-samples/BRCA-only)'''
    dfs = [p['df'] for row in panels for p in row]
    dim_colors = build_color_map(dfs)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True, gridspec_kw={'hspace': 0.08, 'wspace': 0.05})
    for row_axes, row_panels in zip(axes, panels):
        for ax, panel in zip(row_axes, row_panels):
            plot_panel(ax, panel['df'], dim_colors, panel.get('dim'), benchmark_ba=panel.get('benchmark_ba'), ylim=ylim)

    n_rows, n_cols = axes.shape
    for (row, col), ax in np.ndenumerate(axes):
        ax.label_outer()
        ax.set_xlabel("")
        if row != n_rows - 1:
            ax.tick_params(axis='x', which='both', length=0)
        if col != 0:
            ax.tick_params(axis='y', which='both', length=0)

    for ax, col_label in zip(axes[0], col_labels):
        ax.set_title(col_label, size=14, )

    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.15, hspace=0.08, wspace=0.05)
    topleft_pos = axes[0, 0].get_position()
    botleft_pos = axes[1, 0].get_position()
    botright_pos = axes[1, 1].get_position()

    row_label_x = 0.055
    for ax, row_label in zip(axes[:, 0], row_labels):
        pos = ax.get_position()
        fig.text(row_label_x, (pos.y0 + pos.y1) / 2, row_label, size=14, ha='center', va='center', rotation=90)

    grid_ycenter = (topleft_pos.y1 + botleft_pos.y0) / 2
    fig.text(0.015, grid_ycenter, "Subtype Recognition (Mean BA)", size=14, ha='center', va='center', rotation=90,  fontweight='bold')

    grid_xcenter = (botleft_pos.x0 + botright_pos.x1) / 2
    fig.text(grid_xcenter, 0.09, "Anchors", size=14, ha='center', va='center',  fontweight='bold')

    handles = build_legend(dim_colors)
    fig.legend(handles=handles, title='Latent Dim', loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=len(handles))
    outfile_save(fig, outfile)
    return fig

def main():
    args = get_args()
    if args.grid:
        # get_rootname() strips at "_alignment_learning_curve", so the plain and _brca
        # variants of the same direction share a rootname; pass explicit statpaths so
        # --savestats doesn't have the brca run silently overwrite the non-brca one.
        tcga_meta, _, tcga_meta_ba = prepare_data_22(jsonpath=f"{args.resultsdir}/tcga>meta_alignment_learning_curve.json", savestats=args.savestats, statpath="../benchmarking_stats/tcga>meta_accuracy_by_anchor.tsv")
        tcga_meta_brca, _, tcga_meta_brca_ba = prepare_data_22(jsonpath=f"{args.resultsdir}/tcga>meta_alignment_learning_curve_brca.json", savestats=args.savestats, statpath="../benchmarking_stats/tcga>meta_brca_accuracy_by_anchor.tsv")
        meta_tcga, _, meta_tcga_ba = prepare_data_22(jsonpath=f"{args.resultsdir}/meta>tcga_alignment_learning_curve.json", savestats=args.savestats, statpath="../benchmarking_stats/meta>tcga_accuracy_by_anchor.tsv")
        meta_tcga_brca, _, meta_tcga_brca_ba = prepare_data_22(jsonpath=f"{args.resultsdir}/meta>tcga_alignment_learning_curve_brca.json", savestats=args.savestats, statpath="../benchmarking_stats/meta>tcga_brca_accuracy_by_anchor.tsv")

        dim_a, dim_a_brca, dim_b, dim_b_brca = args.dims
        panels = [
            [{'df': tcga_meta, 'benchmark_ba': tcga_meta_ba, 'dim': dim_a}, {'df': tcga_meta_brca, 'benchmark_ba': tcga_meta_brca_ba, 'dim': dim_a_brca}],
            [{'df': meta_tcga, 'benchmark_ba': meta_tcga_ba, 'dim': dim_b}, {'df': meta_tcga_brca, 'benchmark_ba': meta_tcga_brca_ba, 'dim': dim_b_brca}],
        ]
        create_figure_grid(
            panels=panels,
            row_labels=['TCGA to METABRIC', 'METABRIC to TCGA'],
            col_labels=['All Cancer Types', 'BRCA Subset'],
            ylim=args.ylim if args.ylim is not None else [0.4, 0.84],
            outfile=args.outfile if args.outfile is not None else "./fig31.svg")
    else:
        dim_mean_anchor, ovr_mean_anchor, benchmark_ba = prepare_data_22(jsonpath=args.jsonpath, savestats=args.savestats)
        df = dim_mean_anchor
        create_figure(
            df,
            outfile=args.outfile if args.outfile is not None else "../figures/fig22_accuracy_by_anchor.svg",
            benchmark_ba=benchmark_ba,
            dim=args.dim,
            ylim=args.ylim if args.ylim is not None else [0.375, 0.75])

if __name__ == "__main__":
    main()
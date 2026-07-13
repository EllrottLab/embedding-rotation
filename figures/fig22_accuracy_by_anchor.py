#!/usr/bin/env python3

import argparse
import json
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import seaborn as sns
sys.path.append(os.path.abspath(".."))
from common import outfile_save

def get_args():
    parser = argparse.ArgumentParser(description="Add later")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from genesplit_alignment_learning_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/fig22_accuracy_by_anchor.svg", help="Path to save the figure or None to skip.(Ex: ../figures/fig22_accuracy_by_anchor.svg).")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Latent dimension to focus plot on (default: 512).")
    parser.add_argument("-y", "--ylim", nargs=2, type=float, default=[0.375, 0.75], help="Y-axis limits as two floats, low high (Default: 0.375 0.75).")
    parser.add_argument("--savestats", action="store_true", help="Save the stats output from prepare_data (default: No Save).")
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

def prepare_data_22(jsonpath: str = "../results/tcga_genesplit_alignment_learning_curve.json", savestats: bool = False, statpath = None):
    '''Prepares data for Figure 2.2 and 3.1 by creating a df containing the mean BA for each dim by number of anchors and a df containing the overall mean BA by number of anchors.'''
    acc_by_anchor, benchmark_ba = load_learning_curve(jsonpath)

    # Collapse tissue/fold/repeat within each seed so the SE is reproducibility across independent seeds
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

def create_figure(df, outfile = None, benchmark_ba: float = None, dim: int = 512, ylim: list = [0.375, 0.75]):
    dim = dim
    '''Creates a learning curve plot as described in README.md 2.2 and 3.1'''
    if "Latent Dim" not in df.columns:
        raise ValueError("Expects dim_mean_anchor, not ovr_mean_anchor.")

    fig = plt.figure(figsize=(8,5))

    dims_sorted = sorted(df['Latent Dim'].unique())
    dim_colors = dict(zip(dims_sorted, sns.color_palette("colorblind", n_colors=len(dims_sorted))))

    for dimi, g in df.groupby('Latent Dim'):
        if dimi == dim:
            alpha = 1.0
        else:
            alpha = 0.4
        line = plt.plot(g['num_anchors'], g['mean'], label=str(dimi), marker='o', markersize=4, linewidth=1, alpha=alpha, markeredgewidth=0, color=dim_colors[dimi])
        plt.fill_between(g['num_anchors'], g['mean'] - g['se'], g['mean'] + g['se'], color=line[0].get_color(), alpha=alpha / 3, edgecolor='none')

    if benchmark_ba is not None:
        plt.axhline(y=benchmark_ba, color="black", linewidth=1.5, linestyle="--")
    
    plt.legend(title='Latent Dim', loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=df['Latent Dim'].nunique())
    plt.xlabel("Anchors", size = 14)
    plt.ylabel("Subtype Recognition (Mean BA)", size = 14)
    plt.yticks(size=12)
    plt.xticks(size=12)
    plt.grid(color="lightgrey")
    ax = plt.gca()
    ax.set_xticks(range(200, 1000, 100), minor=True)
    ax.grid(True, which='minor', axis='x', color='lightgrey', linewidth=0.5)
    plt.ylim(ylim[0], ylim[1]) #0.75 if benchmark_ba is None else max(0.75, benchmark_ba + 0.05).. what?
    plt.xscale('log')
    plt.tight_layout()
    outfile_save(fig, outfile)
    return fig

def main():
    args = get_args()
    dim_mean_anchor, ovr_mean_anchor, benchmark_ba = prepare_data_22(jsonpath=args.jsonpath, savestats=args.savestats)
    df = dim_mean_anchor
    create_figure(df, outfile=args.outfile, benchmark_ba=benchmark_ba, ylim=args.ylim)

if __name__ == "__main__":
    main()
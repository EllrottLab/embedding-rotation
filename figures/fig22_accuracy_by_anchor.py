#!/usr/bin/env python3

import argparse
import json
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(".."))
from notebooks.common import outfile_save

def get_args():
    parser = argparse.ArgumentParser(description="Add later")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from genesplit_alignment_learning_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/fig22_accuracy_by_anchor.svg", help="Path to save the figure or None to skip.(Ex: ../figures/fig22_accuracy_by_anchor.svg).")
    parser.add_argument("--meanfig", action="store_true", help="Generate the mean plot (rather than by dim).")
    parser.add_argument("--savestats", action="store_true", help="Save the stats output from prepare_data (default: No Save).")
    return parser.parse_args()

def load_learning_curve(jsonpath: str):
    '''Load a learning curve JSON of shape {"benchmark_ba": float, "data": {dim: {seed or "no-seed": [records]}}}
    into a flat DataFrame plus the benchmark_ba reference value (or None if absent).'''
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
    '''
    Prepares data for Figure 2.2 and 3.1 by creating a df containing the mean BA for each dim by number of anchors and a df containing the overall mean BA by number of anchors.
        - jsonpath: JSON output from genesplit_alignment_learning_curve.py or metabric_alignment_learning_curve.py
        - savestats: Save overall mean accuracy by anchor as tsv (default = False)
        - statpath: Override default stat save path (default: auto-derived from jsonpath)
    '''
    acc_by_anchor, benchmark_ba = load_learning_curve(jsonpath)

    dim_mean_anchor = acc_by_anchor.groupby(['dim','num_anchors'])['ba'].agg(['mean','std','count']).reset_index()
    dim_mean_anchor['se'] = dim_mean_anchor['std'] / np.sqrt(dim_mean_anchor['count'])
    dim_mean_anchor.rename(columns={'dim':'Latent Dim'}, inplace=True)

    ovr_mean_anchor = acc_by_anchor.groupby(['num_anchors'])['ba'].agg(['mean','std','count']).reset_index()

    if savestats:
        if statpath is None:
            statpath = f"../benchmarking_stats/{get_rootname(jsonpath)}_accuracy_by_anchor.tsv"
        ovr_mean_anchor.to_csv(statpath, sep="\t", index=False)

    return dim_mean_anchor, ovr_mean_anchor, benchmark_ba

def create_figure(df, meanfig: bool = False, outfile = None, benchmark_ba: float = None):
    '''
    Creates a learning curve plot as described in README.md 2.2 and 3.1.
        - df: Pass dim_mean_anchor (meanfig=False) or ovr_mean_anchor (meanfig=True) from prepare_data_22
        - meanfig: Plot overall mean curve instead of by-dim (default: False)
        - outfile: Path to save figure (default: None -> No Save)
    '''
    if meanfig and "Latent Dim" in df.columns:
        raise ValueError("meanfig=True expects ovr_mean_anchor, not dim_mean_anchor.")
    if not meanfig and "Latent Dim" not in df.columns:
        raise ValueError("meanfig=False expects dim_mean_anchor, not ovr_mean_anchor.")

    fig = plt.figure(figsize=(8,5))

    if meanfig:
        plt.plot(df['num_anchors'], df['mean'], marker='o', color = "black") # sns for pal

        if outfile is not None:
            if not outfile.endswith(".svg"):
                outfile += ".svg"
            outfile = outfile.replace(".svg", "_mean.svg")

    else:
        for dim, g in df.groupby('Latent Dim'):
            plt.plot(g['num_anchors'], g['mean'], label=str(dim), marker='o', alpha=0.6) # Import sns if palette is desired

    if benchmark_ba is not None:
        plt.axhline(y=benchmark_ba, color="black", linewidth=1.5, linestyle="--")

    if meanfig:
        if benchmark_ba is not None:
            plt.legend(loc='lower right')
    else:
        plt.legend(title='Latent Dim', loc='lower right')

    plt.xlabel("Anchors for Rotational Alignment", size = 14)
    plt.ylabel("Subtype Recognition (Mean BA)", size = 14)
    plt.yticks(size=12)
    plt.xticks(size=12)
    plt.grid(color="lightgrey")
    ymax = 0.85 #0.75 if benchmark_ba is None else max(0.75, benchmark_ba + 0.05)
    plt.ylim(0.3, ymax)
    plt.tight_layout()

    outfile_save(fig, outfile)
    return fig

def main():
    args = get_args()
    dim_mean_anchor, ovr_mean_anchor, benchmark_ba = prepare_data_22(jsonpath=args.jsonpath, savestats=args.savestats)
    df = ovr_mean_anchor if args.meanfig else dim_mean_anchor
    create_figure(df, meanfig=args.meanfig, outfile=args.outfile, benchmark_ba=benchmark_ba)

if __name__ == "__main__":
    main()
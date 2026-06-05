#!/usr/bin/env python3

import argparse
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler

def get_args():
    parser = argparse.ArgumentParser(description="Add Later")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280],help="Latent dimensions to evaluate.")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/tcga_genesplit_gene_reconstruction.{d}.tsv",help="Reconstruction tsv path (use {d} for dim).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/fig24_reconstruction_performance.svg", help="Path to save the figure.")
    return parser.parse_args()


def prepare_data_24(dims: list = [64, 128, 256, 512, 768, 1024, 1280], 
                    tsvpath: str = "../results/tcga_genesplit_gene_reconstruction.{d}.tsv",
                    savestats: bool = False):
    
    '''Prepares data for Figure 2.4. Returns a DataFrame of per-gene mean reconstruction and difference (Across all dims).'''
    all_dims = []
    for dim in dims:
        path = tsvpath.format(d=dim)
        df = pd.read_csv(path, sep="\t", index_col=0)
        all_dims.append(df.loc["mean_diff"])

    common_idx = all_dims[0].index
    for d in all_dims[1:]:
        common_idx = common_idx.intersection(d.index)
    all_dims = [d.loc[common_idx] for d in all_dims]

    mean_diff = pd.concat(all_dims, axis=1).mean(axis=1)
    result = pd.DataFrame({"mean_diff": mean_diff, "delta": mean_diff - mean_diff.mean()}).sort_values("mean_diff", ascending=True)

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        result.to_csv("../benchmarking_stats/fig24_reconstruction_performance_stats.tsv", sep="\t", index = True)

    return result

def create_figure_24(
        result: pd.DataFrame,
        outfile = None, #"../figures/fig24_reconstruction_performance.svg",
        color: str = "#aaaaaa"):
    
    '''
    Creates a sortd bar chart of per-gene reconstruction difference as described in README.md 2.4.
        - result: DataFrame from prepare_data_24
        - outfile: Path to save figure (default: None -> No Save)
    '''

    sorted_df = result.sort_values("delta")
    x = np.arange(len(sorted_df))

    fig, ax = plt.subplots(figsize=(12, 3.5))

    ax.bar(x, sorted_df["delta"], color=color, width=1.0, linewidth=0)
    ax.axhline(y=0, color="black", linestyle="--", linewidth=0.8, alpha=0.7, label= "Mean Normalized Reconstruction Error")

    ax.set_axisbelow(True)
    ax.grid(color="lightgrey", axis="y")

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(np.floor(ymin / 0.05) * 0.05, np.ceil(ymax / 0.05) * 0.05)
    ax.set_ylabel("Relative Reconstruction Error", size=14)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_xticks([])

    plt.tight_layout()

    if outfile:
        dpi = 300
        save_dir = os.path.dirname(outfile)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fig.savefig(outfile, format="svg", bbox_inches="tight", dpi=dpi)
        print(f"Saved Figure 2.4 to {outfile}")

    return fig

def main():
    args = get_args()
    result = prepare_data_24(dims=args.dims, tsvpath=args.tsvpath)
    create_figure_24(result, outfile=args.outfile)

if __name__ == "__main__":
    main()
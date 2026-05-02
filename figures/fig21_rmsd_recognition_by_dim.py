#!/usr/bin/env python3

import os
import sys 
import argparse
import numpy as np
import pandas as pd  
sys.path.append(os.path.abspath(".."))
from notebooks.common import json_to_df
np.random.seed(123)
import matplotlib.pyplot as plt

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/tcga_genesplit.{d}.json", help="Path to the json files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--savepath", type=str, default="../figures/fig21_rmsd_recognition_by_dim.svg", help="Path to save the figure (Ex: ../figures/fig21_rmsd_recognition_by_dim.svg).")
    parser.add_argument("--seefigure", action="store_true", help="Show the figure (flag).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()


def prepare_data_21(dims = [64, 128, 256, 512, 768, 1024, 1280], 
                 jsonpath = "../results/tcga_genesplit.{d}.json",
                 tsvpath = "../results/tcga_genesplit_rmsd.{d}.tsv",
                 savestats = False):
    '''Prepares the data for Figure 2.1 by creating a combined DataFrame. Please pass the json and tsv pahts output from Figure_1_pancan_performance.py.'''
    
    def create_joined_df(json_path:str, tsv_path:str):
        '''Creates df containing the RMSD and the Transfer-Test-Balanced (Subtype Recognition) for each seed using the tcga_genesplit outputs from the Figure_1_pancan_performance.py'''
        df = json_to_df(json_path)
        counts = df.groupby("seed").size().to_frame("n")
        agg = df.groupby("seed")[["transfer_test_balanced", "test_balanced"]].mean()
        agg["transfer_test_ratio"] = (agg["transfer_test_balanced"] / agg["test_balanced"])
        sub_df = agg[["transfer_test_balanced", "transfer_test_ratio"]]
        rmsd_df = pd.read_csv(tsv_path, delimiter="\t")
        rmsd_df.columns = rmsd_df.columns.str.replace(r'^gene_split_', '', regex=True)
        rmsd_series = rmsd_df.drop("Unnamed: 0", axis=1).mean().to_frame()
        rmsd_series.index.name = "seed"
        rmsd_series.rename(columns={rmsd_series.columns[0]: "rmsd"}, inplace=True)
        joined = sub_df.join(rmsd_series, on="seed")
        joined = joined.join(counts)
        return joined

    def weighted_mean(df, value_cols, weight_col):
        '''Calculates weighted mean for the specified value columns using the specified weight column.'''
        return pd.Series({
            col: (df[col] * df[weight_col]).sum() / df[weight_col].sum()
            for col in value_cols})
    print("\tPreparing data for Figure 2.1...")
    dfs = {}
    for d in dims:
        json = jsonpath.format(d=d)
        tsv = tsvpath.format(d=d)
        dfs[d] = create_joined_df(json, tsv)
        
    combined = pd.concat(dfs, names=["dim", "seed"]).reset_index(level="dim")
    # Select only the columns needed for the weighted mean before applying
    means = (
        combined.groupby("dim")[["transfer_test_balanced", "rmsd", "transfer_test_ratio", "n"]]
        .apply(lambda x: weighted_mean(x, ["transfer_test_balanced", "rmsd", "transfer_test_ratio"], "n"))
    )

    if savestats:
        if not os.path.exists("../benchmarking_stats"): 
            os.makedirs("../benchmarking_stats")
        means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_stats.tsv", sep="\t")
    return combined, means

def create_figure21(combined,
                     means, 
                     savepath = "../figures/fig21_rmsd_recognition_by_dim.svg",
                     pad = 0.01, 
                     color_a = "#d62728",
                     color_b = "#1f77b4",
                     seefig: bool = True,
                     savefig: bool = True):
    '''Cretes a dual-axis plot as described in README.md 2.1. Pass the combined and means df from the prepare_data_21 function.'''

    print("\tCreating Figure 2.1...")
    dims = combined["dim"].unique()
    seeds = combined.index.unique()

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    for seed in seeds:  # Seed Plots (All Vals)
        seed_data = combined[combined.index == seed].set_index("dim")
        x = seed_data.index.tolist()
        ax1.plot(x, seed_data["rmsd"], color=color_a, alpha=0.2, linewidth=1, zorder=2)
        ax2.plot(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.2, linewidth=1, zorder=2)
        ax1.scatter(x, seed_data["rmsd"], color=color_a, alpha=0.3, s=25, zorder=3)
        ax2.scatter(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.3, s=25, zorder=3)

    ax1.plot(dims, means.loc[dims, "rmsd"], color=color_a, linewidth=2, zorder=6)
    ax2.plot(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, linewidth=2, zorder=6)
    ax1.scatter(dims, means.loc[dims, "rmsd"], color=color_a, s=70, marker="D", zorder=7, label="Mean RMSD")
    ax2.scatter(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, s=70, marker="D", zorder=7, label="Mean BA")

    ax1.set_ylim( combined["rmsd"].min() - pad, combined["rmsd"].max() + pad) # Do not need to scale dual-axis, units are NOT comparable
    ax2.set_ylim(combined["transfer_test_balanced"].min() - pad, combined["transfer_test_balanced"].max() + pad)

    ax1.set_xlabel("VAE Latent Dimensions", size=14)
    ax1.set_ylabel("Reconstruction Error (RMSD)", color=color_a, size=14)
    ax2.set_ylabel("Subtype Recognition (BA)", color=color_b, size=14)
    ax1.tick_params(axis="y", labelcolor=color_a)
    ax2.tick_params(axis="y", labelcolor=color_b)
    ax1.set_xticks(dims)
    ax1.set_xticklabels(dims, size=12)
    ax1.tick_params(axis="y", labelsize=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")
    plt.grid(color="lightgrey")
    plt.tight_layout()

    if seefig:
        plt.show()

    if savefig:
        dpi = 300
        print(f"\tSaving Figure 2.1 to {savepath}")
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight", format="svg")

    plt.close(fig)

def main():
    """Main function to prepare data and create Figure 2.1. Please run Figure_1_pancan_performance.py first."""
    args = get_args()
    combined, means = prepare_data_21(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, savestats=args.savestats)
    create_figure21(combined, means, savepath=args.savepath, seefig=args.seefigure)

if __name__ == "__main__":
    main()
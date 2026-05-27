#!/usr/bin/env python3

import os
import sys 
import argparse
import numpy as np
import pandas as pd  
sys.path.append(os.path.abspath(".."))
from notebooks.common import json_to_df
import matplotlib.pyplot as plt

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/tcga_genesplit.{d}.json", help="Path to the json files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--savepath", type=str, default="../figures/fig21_rmsd_recognition_by_dim.svg", help="Path to save the figure (Ex: ../figures/fig21_rmsd_recognition_by_dim.svg).")
    parser.add_argument("--nodecode", action="store_true", help="Flag to indicate if the json files passed to the jsonpath argument are from the nodecode experiment. Othersie, assumes regular (with reconstruction).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()


def prepare_data_21(dims = [64, 128, 256, 512, 768, 1024, 1280], 
                 jsonpath = "../results/tcga_genesplit.{d}.json",
                 tsvpath = "../results/tcga_genesplit_rmsd.{d}.tsv",
                 savestats = False,
                 nodecode:bool = False):
    '''Prepares the data for Figure 2.1 by creating a combined DataFrame. Please pass the json and tsv pahts output from Figure_1_pancan_performance.py.'''
    
    def create_joined_df(json_path:str, tsv_path:str):
        '''Creates df containing the RMSD and the Transfer-Test-Balanced (Subtype Recognition) for each seed using the tcga_genesplit outputs from the Figure_1_pancan_performance.py'''
        df = json_to_df(json_path)
        counts = df.groupby("seed").size().to_frame("n")
        agg = df.groupby("seed")[["transfer_test_balanced", "test_balanced"]].mean()
        sub_df = agg[["transfer_test_balanced", "test_balanced"]]
        rmsd_df = pd.read_csv(tsv_path, delimiter="\t")
        rmsd_df["seed"] = rmsd_df["seed"].str.replace(r'^gene_split_', '', regex=True)
        rmsd_cols = [col for col in rmsd_df.columns if col.startswith('rmsd_')]
        rmsd_series = rmsd_df.groupby('seed')[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean()))
        joined = sub_df.join(rmsd_series, on="seed")
        joined = joined.join(counts)
        return joined

    """
    def weighted_mean(df, value_cols, weight_col): # Should not need to be weighted, but just in case
        '''Calculates weighted mean for the specified value columns using the specified weight column.'''
        return pd.Series({
            col: (df[col] * df[weight_col]).sum() / df[weight_col].sum()
            for col in value_cols})
    """

    print("Preparing data for Figure 2.1...")
    dfs = {}
    for d in dims:
        json = jsonpath.format(d=d)
        tsv = tsvpath.format(d=d)
        dfs[d] = create_joined_df(json, tsv)
        
    combined = pd.concat(dfs, names=["dim", "seed"]).reset_index(level="dim")
    if (combined.groupby("seed")["n"].nunique() > 1).any():
        raise ValueError("Error: Sample size 'n' is not consistant across seeds. Please review your data, and, if necessary, edit this code.")
                         
    means = combined.groupby("dim")[["transfer_test_balanced", "test_balanced", "rmsd_2emb_1embrot", "rmsd_2raw_1embrotdec"]].mean()

    if savestats:
        if not os.path.exists("../benchmarking_stats"): 
            os.makedirs("../benchmarking_stats")
        if nodecode:
            means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_nodecode_stats.tsv", sep="\t")
        else:
            means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_stats.tsv", sep="\t")

    return combined, means

def create_figure21(combined,
                     means, 
                     savepath = "../figures/fig21_rmsd_recognition_by_dim.svg",
                     pad = 0.01, 
                     nodecode:bool = False,
                     color_a = "#d62728",
                     color_b = "#1f77b4",
                     save_fig: bool = True):
    '''Cretes a dual-axis plot as described in README.md 2.1. Pass the combined and means df from the prepare_data_21 function. If a nodecode result (json) was passed to the prepare_data_21 function, set nodecode to True.'''

    print("Creating Figure 2.1...")
    dims = combined["dim"].unique()
    seeds = combined.index.unique()

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()
    if nodecode:
        rmsd_option = "rmsd_2emb_1embrot"
    else:
        rmsd_option = "rmsd_2raw_1embrotdec"

    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("dim")
        x = seed_data.index.tolist()
        
        ax1.plot(x, seed_data[rmsd_option], color=color_a, alpha=0.1, linewidth=0.8)
        ax1.scatter(x, seed_data[rmsd_option], color=color_a, alpha=0.15, marker = "o", s=20)
        
        ax2.plot(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.1, linewidth=0.8)
        ax2.scatter(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.15, marker = "D", s=20)

    ax1.plot(dims, means.loc[dims, rmsd_option], color=color_a, linewidth=2.5, zorder=5, linestyle="--")
    ax2.plot(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, linewidth=2.5, zorder=5)

    ax1.scatter(dims, means.loc[dims, rmsd_option], color=color_a, s=70, marker="o", zorder=6,
                label="Mean RMSD" + " (Emb vs Emb-Rot)" if nodecode else "Mean RMSD" + " (Raw vs Emb-Rot-Dec)")
                
    ax2.scatter(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, s=70, marker="D", zorder=6,
                label="Mean BA (Transfer Test)")

    ax1.set_ylim(combined[rmsd_option].min() - pad, combined[rmsd_option].max() + pad)
    ax2.set_ylim(combined["transfer_test_balanced"].min() - pad, combined["transfer_test_balanced"].max() + pad)

    ax1.set_xlabel("VAE Latent Dimensions", fontsize=14)

    if nodecode:
        ax1.set_ylabel("Alignment Error (RMSD)", color=color_a, fontsize=14)
        savepath = savepath.replace(".svg", "_nodecode.svg")
    else:
        ax1.set_ylabel("Reconstruction Error (RMSD)", color=color_a, fontsize=14)

    ax2.set_ylabel("Subtype Recognition (Mean BA)", color=color_b, fontsize=14)

    ax1.tick_params(axis="y", labelcolor=color_a, labelsize=12)
    ax2.tick_params(axis="y", labelcolor=color_b, labelsize=12)
    ax1.set_xticks(dims)
    ax1.set_xticklabels(dims, fontsize=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=10, loc="upper left")

    plt.grid(axis="y", color="lightgrey", alpha=0.5)
    plt.tight_layout()

    if save_fig:
        dpi = 300
        print(f"Saving Figure 2.1 to {savepath}")
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight", format="svg")

    return fig

def main():
    """Main function to prepare data and create Figure 2.1. Please run Figure_1_pancan_performance.py first."""
    args = get_args()
    combined, means = prepare_data_21(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, savestats=args.savestats, nodecode=args.nodecode)
    create_figure21(combined, means, savepath=args.savepath, nodecode=args.nodecode, save_fig=True)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3

import argparse
import os 
import sys 
import pandas as pd
import numpy as np 
sys.path.append(os.path.abspath(".."))
from notebooks.common import load_tcga_types, json_to_df
import matplotlib.pyplot as plt
np.random.seed(123)

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/tcga_genesplit.{d}.json", help="Path to the json files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--savepath", type=str, default="../figures/fig23_rmsd_recognition_by_cancer.svg", help="Path to save the figure (Ex: ../figures/fig23_rmsd_recognition_by_cancer.svg).")
    parser.add_argument("-m", "--metric", type=str, default="f1", help="Metric to evaluate for recognition (Ex: f1, overba, recall).")
    parser.add_argument("--seefigure", action="store_true", help="Show the figure (flag).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()

def prepare_data_23(
        dims:list = [64, 128, 256, 512, 768, 1024, 1280],
        jsonpath:str = "../results/tcga_genesplit.{d}.json",
        tsvpath:str = "../results/tcga_genesplit_rmsd.{d}.tsv",
        metric:str = "f1",
        savestats:bool = False):
    '''Prepares the data for Figure 2.3 by creating long-format DataFrames for the specified metric and RMSD. Please pass the json and tsv paths output from Figure_1_pancan_performance.py.'''
    if metric not in ["f1", "overba", "recall"]:
        raise ValueError("Invalid metric specified. Please choose from 'f1', 'overba', or 'recall'.")

    print("\tPreparing data for Figure 2.3...")
    all_dfs = []
    all_rmsd_dfs = []

    # F1 Balanced,
    # Recall missing a case bad
    # ovrba: One vs rest balanced accuracy

    for dim in dims:
        df = json_to_df(jsonpath.format(d=dim))
        df["dim"] = dim
        all_dfs.append(df)
        
        rmsd_df = pd.read_csv(tsvpath.format(d=dim), sep="\t", index_col=0)
        rmsd_df["dim"] = dim
        all_rmsd_dfs.append(rmsd_df)

    all_dfs = pd.concat(all_dfs)

    sel_cols = [c for c in all_dfs.columns if c.startswith(f"transfer_test_{metric}_")] #METRIC
    latentstats_long = all_dfs.melt(
        id_vars=["seed", "fold", "dim"],
        value_vars=sel_cols,
        var_name="subtype",
        value_name="score")
    latentstats_long["subtype"] = latentstats_long["subtype"].str.replace(f"transfer_test_{metric}_", "") # METRIC

    rmsd_df = pd.concat(all_rmsd_dfs)
    tcga_types = load_tcga_types()
    pancan_samples = tcga_types.index.intersection(rmsd_df.index)
    rmsd_pancan = rmsd_df.loc[rmsd_df.index.isin(pancan_samples)]
    rmsd_pancan_with_subtype = rmsd_pancan.copy()
    rmsd_pancan_with_subtype["subtype"] = rmsd_pancan_with_subtype.index.map(tcga_types.map(lambda x: x.split("_")[0]))

    rmsd_long = rmsd_pancan_with_subtype.melt(
        id_vars=["subtype", "dim"],
        var_name="model",
        value_name="rmsd")
    rmsd_long["seed"] = rmsd_long["model"].str.replace("gene_split_", "")

    latentstats_long["metric"] = metric # SET METRIC NAME
    latentstats_long = latentstats_long.rename(columns={"score": "value"})
    latentstats_long = latentstats_long.groupby(['subtype','seed','dim'])['value'].mean().reset_index(name='value') # average to subtype, seed, dim level
    rmsd_long["metric"] = "RMSD"
    rmsd_long = rmsd_long.rename(columns={"rmsd": "value"})
    rmsd_long = rmsd_long.groupby(['subtype','seed','dim'])['value'].mean().reset_index(name='value') # average to match latentstats_long

    if savestats:
        if not os.path.exists("../benchmarking_stats"): 
            os.makedirs("../benchmarking_stats")
        combined = pd.concat([latentstats_long, rmsd_long], ignore_index=True)
        combined.to_csv("../benchmarking_stats/fig23_rmsd_recognition_by_cancer_stats.tsv", sep="\t", index=False)

    return(latentstats_long, rmsd_long)

def create_figure23(
        latentstats_long:pd.DataFrame,
        rmsd_long:pd.DataFrame,
        savepath:str = "../figures/fig23_rmsd_recognition_by_cancer.svg",
        color_a = "#d62728",
        color_b = "#1f77b4",
        seefig:bool = True,
        savefig:bool = True,
        metric:str = "f1"):
    
    '''Creates a dual-axis plot as desribed in README.md 2.3. Pass the long-format DataFrames from the prepare_data_23 function.'''
    print("\tCreating Figure 2.3...")

    plt.figure(figsize=(8,5))
    subtypes = sorted(latentstats_long["subtype"].unique())
    x = np.arange(len(subtypes))

    offset = 0
    fig, ax2 = plt.subplots(figsize=(8, 5))
    ax1 = ax2.twinx()

    for i, subtype in enumerate(subtypes):
        y = rmsd_long[rmsd_long["subtype"] == subtype]["value"]
        x_vals = np.full(len(y), x[i] - offset)

        #mean_val = y.mean()
        #x_pos = x[i] - offset
        ax2.scatter(x_vals, y, alpha=0.3, color=color_a, s= 5)
        ax2.plot([x[i] - offset], [y.mean()], marker="_",
                markersize=8, markeredgewidth=3, color=color_a)
        """ax2.text(x_pos, 0, f"{mean_val:.3f}",
            transform=ax2.get_xaxis_transform(),
            ha="center", va="bottom", color = color_a)"""

    for i, subtype in enumerate(subtypes):
        y = latentstats_long[latentstats_long["subtype"] == subtype]["value"]
        x_vals = np.full(len(y), x[i] + offset)   # shift to right
        
        #mean_val = y.mean()
        #x_pos = x[i] + offset
        ax1.scatter(x_vals, y, alpha=0.3, color=color_b, s = 5)
        ax1.plot([x[i] + offset], [y.mean()], marker="_",
                markersize=8, markeredgewidth=3, color=color_b)
        """ax1.text(x_pos, 0, f"{mean_val:.3f}",
            transform=ax2.get_xaxis_transform(),
            ha="center", va="bottom", color = color_b)"""

    ax1.set_axisbelow(True)
    ax2.set_axisbelow(True)
    #ax2.grid(color = "lightgrey", axis = "y")
    ax2.grid(color = "lightgrey", axis = "x")
    ax1.set_ylabel(f"Mean {metric.upper()}", color=color_b, size = 14)
    ax1.tick_params(axis='y', labelcolor=color_b, labelsize = 12)#, size = 12)
    ax2.set_ylabel("Mean RMSD", color=color_a, size = 14)
    ax2.tick_params(axis='y', labelcolor=color_a, labelsize = 12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(subtypes, size = 12, rotation=90) # Rotate for readability
    plt.tight_layout()

    if seefig:
        plt.show()
    
    if savefig:
        dpi = 300
        print(f"\tSaving Figure 2.3 to {savepath}")
        fig.savefig(savepath, format="svg",bbox_inches="tight", dpi=dpi)
    
    plt.close(fig)

def main():
    '''Main function to prepare data and create figure 2.3 (RNSD and Recognition by Cancer Subtype).'''
    args = get_args()
    latentstats_long, rmsd_long = prepare_data_23(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, metric=args.metric, savestats=args.savestats)
    create_figure23(latentstats_long, rmsd_long, savepath=args.savepath, seefig=args.seefigure, savefig=True, metric=args.metric, savestats=args.savestats)
    

if __name__ == "__main__":
    main()
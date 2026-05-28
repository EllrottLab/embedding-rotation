#!/usr/bin/env python3

import argparse
import os 
import sys 
import pandas as pd
import numpy as np 
sys.path.append(os.path.abspath(".."))
from notebooks.common import load_tcga_types, json_to_df
import matplotlib.pyplot as plt

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/tcga_genesplit.{d}.json", help="Path to the json files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from Figure_1_pancan_performance.py (Ex: ../results/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--savepath", type=str, default="../figures/fig23_rmsd_recognition_by_cancer.svg", help="Path to save the figure (Ex: ../figures/fig23_rmsd_recognition_by_cancer.svg).")
    parser.add_argument("-m", "--metric", type=str, default="f1", help="Metric to evaluate for recognition (Currently: f1, recall).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()

def prepare_data_23(
        dims:list = [1024],# Single Seed #[64, 128, 256, 512, 768, 1024, 1280],
        jsonpath:str = "../results/tcga_genesplit.{d}.json",
        tsvpath:str = "../results/tcga_genesplit_rmsd.{d}.tsv",
        metric:str = "f1",
        savestats:bool = False):
    '''Prepares the data for Figure 2.3 by creating long-format DataFrames for the specified metric and RMSD. Please pass the json and tsv paths output from Figure_1_pancan_performance.py.'''
    if metric not in ["f1", "recall"]:
        raise ValueError("Invalid metric specified. Please select 'f1' or 'recall'.")

    print("Preparing data for Figure 2.3...")
    all_dfs = []
    all_rmsd_dfs = []

    for dim in dims:
        df = json_to_df(jsonpath.format(d=dim))
        df["dim"] = dim
        all_dfs.append(df)
        
        rmsd_df = pd.read_csv(tsvpath.format(d=dim), sep="\t", index_col=0)
        rmsd_df["dim"] = dim
        all_rmsd_dfs.append(rmsd_df)

    all_dfs = pd.concat(all_dfs)
    all_dfs.rename(columns={"cancer": "tissue"}, inplace=True)

    test_cols = [c for c in all_dfs.columns if f"test_per_class_" in c and "transfer" not in c and c.endswith(f"_{metric}")]
    transfer_cols = [c for c in all_dfs.columns if f"transfer_test_per_class_" in c and c.endswith(f"_{metric}")]

    test_long = all_dfs.melt(
        id_vars=["seed", "fold", "dim", "tissue"], 
        value_vars=test_cols, 
        var_name="subtype", 
        value_name="test")

    transfer_long = all_dfs.melt(
        id_vars=["seed", "fold", "dim", "tissue"], 
        value_vars=transfer_cols, 
        var_name="subtype", 
        value_name="trans")

    test_long["subtype"] = test_long["subtype"].str.replace(f"test_per_class_", "").str.replace(f"_{metric}", "")
    test_long = test_long[["seed", "fold", "dim", "tissue", "subtype", "test"]]
    transfer_long["subtype"] = transfer_long["subtype"].str.replace(f"transfer_test_per_class_", "").str.replace(f"_{metric}", "")
    transfer_long = transfer_long[["seed", "fold", "dim", "tissue", "subtype", "trans"]]

    latentstats_long = test_long.merge(transfer_long, on=["seed", "fold", "dim", "tissue", "subtype"], how="inner")
    latentstats_long["delta"] = latentstats_long["trans"] - latentstats_long["test"] # NaN present for NA subtypes, but will be ignored in mean() below.
    latentstats_long = latentstats_long.groupby(["tissue", "seed", "dim"])[["test", "trans", "delta"]].mean().reset_index() # Average to tissue, seed, dim level

    rmsd_df = pd.concat(all_rmsd_dfs)
    rmsd_df.set_index("sample", inplace=True)

    tcga_types = load_tcga_types()
    pancan_samples = tcga_types.index.intersection(rmsd_df.index)
    rmsd_pancan = rmsd_df.loc[rmsd_df.index.isin(pancan_samples)]#.drop(["seed"], axis=1) # RMSD
    rmsd_pancan_with_tissue = rmsd_pancan.copy()
    rmsd_pancan_with_tissue["tissue"] = rmsd_pancan_with_tissue.index.map(tcga_types.map(lambda x: x.split("_")[0]))

    rmsd_pancan_with_tissue["seed"] = rmsd_pancan_with_tissue["seed"].str.replace("gene_split_", "")
    rmsd_cols = [col for col in rmsd_pancan_with_tissue.columns if col.startswith('rmsd_')]
    rmsd_pancan_with_tissue = rmsd_pancan_with_tissue.groupby(['tissue','seed','dim'])[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean())).reset_index()

    stats_long = latentstats_long.merge(rmsd_pancan_with_tissue, on=["seed", "dim", "tissue"], how="inner").sort_values(["rmsd_2raw_1embrotdec"], ascending=True).reset_index(drop=True)

    if savestats:
        if not os.path.exists("../benchmarking_stats"): 
            os.makedirs("../benchmarking_stats")
        stats_long.to_csv("../benchmarking_stats/fig23_rmsd_recognition_by_cancer_stats.tsv", sep="\t", index=False)

    return(stats_long)

def create_figure23(
        stats_long:pd.DataFrame,
        metric:str = "f1",
        savepath:str = "../figures/fig23_rmsd_recognition_by_cancer.svg",
        color_a = "#d62728",
        color_b = "#1f77b4",
        savefig:bool = True):
    
    '''Creates a dual-axis plot as desribed in README.md 2.3. Pass the long-format DataFrames from the prepare_data_23 function.'''
    print("Creating Figure 2.3...")

    tissues = stats_long.groupby("tissue")["rmsd_2raw_1embrotdec"].mean().sort_values().index

    x = np.arange(len(tissues))
    offset = 0 # Gap between points

    fig, ax2 = plt.subplots(figsize=(8, 5))
    ax1 = ax2.twinx()
    for i, tissue in enumerate(tissues):
        y = stats_long[stats_long["tissue"] == tissue]["rmsd_2raw_1embrotdec"]
        x_vals = np.full(len(y), x[i] - offset)
        
        ax2.scatter(x_vals, y, alpha=0.3, color=color_a, s=5)
        ax2.plot([x[i] - offset], [y.mean()], marker="_",
                markersize=8, markeredgewidth=3, color=color_a)
        
    for i, tissue in enumerate(tissues):
        # Delta on ax1 (right side)
        y = stats_long[stats_long["tissue"] == tissue]["delta"]
        x_vals = np.full(len(y), x[i] + offset)
        
        ax1.scatter(x_vals, y, alpha=0.3, color=color_b, s=5)
        ax1.plot([x[i] + offset], [y.mean()], marker="_",
                markersize=8, markeredgewidth=3, color=color_b)
        ax1.axhline(y=0, color="grey", linestyle="--", linewidth=0.2, alpha=0.5)

    ax1.set_axisbelow(True)
    ax2.set_axisbelow(True)
    ax2.grid(color="lightgrey", axis="x")
    ax1.set_ylabel(f"Δ Mean {metric.upper()}", color=color_b, size=14)
    ax1.tick_params(axis='y', labelcolor=color_b, labelsize=12)
    ax2.set_ylabel("Mean Reconstruction Error (RMSD)", color=color_a, size=14)
    ax2.tick_params(axis='y', labelcolor=color_a, labelsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tissues, size=12, rotation=90)
    plt.tight_layout()
    
    if savefig:
        dpi = 300
        print(f"Saving Figure 2.3 to {savepath}")
        fig.savefig(savepath, format="svg",bbox_inches="tight", dpi=dpi)
    
    return fig

def main():
    '''Main function to prepare data and create figure 2.3 (RNSD and Recognition by Cancer Subtype).'''
    args = get_args()
    stats_long = prepare_data_23(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, metric=args.metric, savestats=args.savestats)
    create_figure23(stats_long, savepath=args.savepath, savefig=True, metric=args.metric)

if __name__ == "__main__":
    main()
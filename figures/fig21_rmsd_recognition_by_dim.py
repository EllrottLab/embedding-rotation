#!/usr/bin/env python3

import os
import sys 
import argparse
import numpy as np
import pandas as pd  
sys.path.append(os.path.abspath(".."))
from common import json_to_df, outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from Figure_1_pancan_performance.py, formats data, and creates figure for gene split RMSD and BA by model latent dim plot")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit.{d}.json", help="Path to the json files output from Figure_1_pancan_performance.py (Ex: ../results/gene_split/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/gene_split/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from Figure_1_pancan_performance.py (Ex: ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig21_rmsd_recognition_by_dim.svg", help="Path to save the figure (Ex: ../figures/svgs/fig21_rmsd_recognition_by_dim.svg).")
    parser.add_argument("--nodecode", action="store_true", help="Flag to indicate if the json files passed to the jsonpath argument are from the nodecode experiment. Othersie, assumes regular (with reconstruction).")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: None, uses the automatic nodecode/full-transform title).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()

def create_joined_df(json_path:str, tsv_path:str):
        '''Creates df containing the RMSD and the BA for each seed using the tcga_genesplit outputs from the Figure_1_pancan_performance.py'''
        df = json_to_df(json_path)
        counts = df.groupby("seed").size().to_frame("n")
        agg = df.groupby("seed")[["transfer_test_balanced", "test_balanced"]].mean()
        sub_df = agg[["transfer_test_balanced", "test_balanced"]]
        rmsd_df = pd.read_csv(tsv_path, delimiter="\t")
        rmsd_df["seed"] = rmsd_df["seed"].str.replace(r'^gene_split_', '', regex=True)
        rmsd_cols = [col for col in rmsd_df.columns if col.startswith('rmsd_')]
        rmsd_series = rmsd_df.groupby('seed')[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean())) # RMSD agg = RMSD Global. tsv has sample rows with rmsd cols already being per samp
        joined = sub_df.join(rmsd_series, on="seed")
        joined = joined.join(counts)
        return joined

def prepare_data_21(dims = [64, 128, 256, 512, 768, 1024, 1280], 
                 jsonpath = "../results/gene_split/tcga_genesplit.{d}.json",
                 tsvpath = "../results/gene_split/tcga_genesplit_rmsd.{d}.tsv",
                 savestats = False,
                 nodecode:bool = False):
    '''Handles Figure_1_pancan_performance.py data and returns combined and means DataFrames of per-seed RMSD and BA by dim'''
    dfs = {}
    for d in dims:
        json = jsonpath.format(d=d)
        tsv = tsvpath.format(d=d)
        dfs[d] = create_joined_df(json, tsv)
        
    combined = pd.concat(dfs, names=["dim", "seed"]).reset_index(level="dim")
    if (combined.groupby("seed")["n"].nunique() > 1).any():
        raise ValueError("Error: Sample size 'n' is not consistant across seeds. This is unexpected. Please review your data, and, if necessary, edit this code.")
                         
    means = combined.groupby("dim")[["transfer_test_balanced", "test_balanced", "rmsd_2emb_1embrot", "rmsd_2raw_1embrotdec", "rmsd_2raw_2embdec"]].mean()
    if savestats:
        if not os.path.exists("../benchmarking_stats"): 
            os.makedirs("../benchmarking_stats")
        if nodecode:
            means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_nodecode_stats.tsv", sep="\t")
        else:
            means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_stats.tsv", sep="\t")

    return combined, means

def create_figure_21(combined,
                     means, 
                     outfile = None, #"../figures/svgs/fig21_rmsd_recognition_by_dim.svg",
                     nodecode:bool = False,
                     title:str = None,
                     color_a = "#d62728",
                     color_b = "#1f77b4"):
    '''Creates dual-axis RMSD and BA vs model latent dim.'''

    dims = combined["dim"].unique()
    seeds = combined.index.unique()

    opts = get_plot_options()
    PLOT_W, PLOT_H = opts["halfwidth"], 2.0
    MARGIN = opts["ylabel_margin"]
    BASE_W, BASE_H = MARGIN + PLOT_W + MARGIN, PLOT_H
    AXES_B = (MARGIN / BASE_W, 0.0, PLOT_W / BASE_W, 1.0)

    fig, ax1 = plt.subplots(figsize=(BASE_W, BASE_H))
    ax2 = ax1.twinx()
    ax1.grid(axis="y", color="lightgrey", alpha=0.5, zorder=1)

    trans_ba = blended_transform_factory(ax1.transData, ax2.transData)
    trans_ba_line = blended_transform_factory(ax1.transAxes, ax2.transData)

    if nodecode:
        rmsd_option = "rmsd_2emb_1embrot"
    else:
        rmsd_option = "rmsd_2raw_1embrotdec"

    stds = combined.groupby("dim")[[rmsd_option, "transfer_test_balanced"]].std()  # Across the 5 genesplit seeds (independent VAE retrains)

    """ ### Code to plot each seeded run in the background ###
    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("dim")
        x = seed_data.index.tolist()
    
        ax1.plot(x, seed_data[rmsd_option], color=color_a, alpha=0.1, linewidth=0.5, zorder=3)
        ax1.scatter(x, seed_data[rmsd_option], color=color_a, alpha=0.15, marker = "o", s=10, zorder=3)
        ax1.plot(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.1, linewidth=0.5, transform=trans_ba, zorder=3)
        ax1.scatter(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.15, marker = "D", s=10, transform=trans_ba, zorder=3)
        """

    ax1.plot(dims, means.loc[dims, rmsd_option], color=color_a, linewidth=1.5, zorder=4)
    ax1.plot(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, linewidth=1.5, transform=trans_ba, zorder=4)

    ax1.scatter(dims, means.loc[dims, rmsd_option], color=color_a, s=16, marker="o", zorder=4, label="Mean RMSD")
    ax1.scatter(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, s=16, marker="D", transform=trans_ba, zorder=4, label="Mean BA")

    ax1.errorbar(dims, means.loc[dims, rmsd_option], yerr=stds.loc[dims, rmsd_option], fmt="none", ecolor=color_a, elinewidth=1.5, capsize=3, zorder=4)
    ax1.errorbar(dims, means.loc[dims, "transfer_test_balanced"], yerr=stds.loc[dims, "transfer_test_balanced"], fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=4)

    ax1.plot([0, 1], [combined["test_balanced"].max()] * 2, color=color_b, linewidth=1.5, linestyle="--", label='Ceiling BA', transform=trans_ba_line, zorder=2)

    ax1.set_ylim(0.04, 0.2)
    ax2.set_ylim(0.4, 0.8)
    ax1.set_xlabel("Model Latent Dimensions")

    if nodecode:
        ax1.set_ylabel("Alignment Error (RMSD)", color=color_a)
        ax1.set_title(title if title is not None else "Embedded and Aligned")
        if outfile is not None:
            if not outfile.endswith(".svg"):
                outfile += ".svg"
            outfile = outfile.replace(".svg", "_nodecode.svg")

    else:
        ax1.set_ylabel("Transform Error (RMSD)", color=color_a)
        ax1.set_title(title if title is not None else "Full Transform")
        ax1.axhline(y=combined["rmsd_2raw_2embdec"].min(), color=color_a, linewidth=1.5, linestyle="--", label='Floor RMSD (Reconstruction)', zorder=2)

    ax2.set_ylabel("Subtype Recognition (Mean BA)", color=color_b)
    ax1.tick_params(axis="y", labelcolor=color_a)
    ax2.tick_params(axis="y", labelcolor=color_b)
    ax1.set_xticks(dims)
    ax1.set_xticklabels(dims)
    ax1.set_position(AXES_B)
    ax2.set_position(AXES_B)

    set_ylabel_margin(ax1, PLOT_W, side="left")
    set_ylabel_margin(ax2, PLOT_W, side="right")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, -0.70), bbox_transform=ax1.transAxes, ncol=4, frameon=True, edgecolor="black", facecolor="white")
    pad_canvas_for_legend(fig, BASE_W, BASE_H)
    outfile_save(fig, outfile, bbox_inches=None)

    return fig

def main():
    args = get_args()
    combined, means = prepare_data_21(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, savestats=args.savestats, nodecode=args.nodecode)
    create_figure_21(combined, means, outfile = args.outfile, nodecode=args.nodecode, title=args.title)

if __name__ == "__main__":
    main()
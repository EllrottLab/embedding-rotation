#!/usr/bin/env python3

import argparse
import json 
import os 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from genesplit_alignment_learning_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--savepath", type=str, default="../figures/fig22_accuracy_by_anchor.svg", help="Path to save the figure (Ex: ../figures/fig22_accuracy_by_anchor.svg).")
    parser.add_argument("--meanfig", action="store_true", help="Generate the mean plot (rather than by dim).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()


def prepare_data_22(jsonpath:str = "../results/tcga_genesplit_alignment_learning_curve.json",
                    savestats: bool = False):
    '''Prepares the data for Figure2.2 by creating an dim_mean_anchor and ovr_mean_anchor DataFrame. Please pass the json path output from genesplit_alignment_learning_curve.py.'''
    print("Preparing data for Figure 2.2...")
    with open(jsonpath) as f:
        doc = json.load(f)

    data = doc.get("data", doc)  #nested data

    rows = []
    for dim_str, records in data.items():
        dim = int(dim_str)
        for seed_str, record_list in records.items():
            seed = int(seed_str)
            for record in record_list:
                ba = float(record.get("ba", float("nan")))
                num_anchors = int(record.get("num_anchors", 0)) #len(R) if (R is not None and hasattr(R, "__len__")) else 0
                rows.append({
                    "dim": dim,
                    "seed": seed,
                    "num_anchors": num_anchors,
                    "ba": ba})

    acc_by_anchor = pd.DataFrame(rows)

    dim_mean_anchor = acc_by_anchor.groupby(['dim','num_anchors'])['ba'].agg(['mean','std','count']).reset_index()
    dim_mean_anchor['se'] = dim_mean_anchor['std'] / np.sqrt(dim_mean_anchor['count'])
    dim_mean_anchor.rename(columns={'dim':'Latent Dim'}, inplace=True)

    ovr_mean_anchor = acc_by_anchor.groupby(['num_anchors'])['ba'].agg(['mean','std','count']).reset_index()

    if savestats:
        if not os.path.exists("../benchmarking_stats"): 
            os.makedirs("../benchmarking_stats")
        ovr_mean_anchor.to_csv("../benchmarking_stats/fig22_accuracy_by_anchor.tsv", sep = "\t", index=False)
    
    return dim_mean_anchor, ovr_mean_anchor

def create_figure22(df,
                    meanfig: bool = False,
                    savepath: str = "../figures/fig22_accuracy_by_anchor.svg",
                    save_fig: bool = True):
    '''Creates a figure of mean balanced accuracy by number of anchors for each latent dimension as described in README.md 2.2, OR the overall mean balanced accuracy by number of anchors. Pass the dim_mean_anchor and ovr_mean_anchor DataFrames from prepare_data_22.'''
    
    fig = plt.figure(figsize=(8,5))

    whichfig = ""

    if meanfig:
        whichfig = "_mean"
        print("Creating Figure 2.2 (Mean)...")
        plt.plot(df['num_anchors'], df['mean'], marker='o', color = "black") # sns for pal

    else:
        print("Creating Figure 2.2 (Mean by Dim)...")
        for dim, g in df.groupby('Latent Dim'):
            plt.plot(g['num_anchors'], g['mean'], label=str(dim), marker='o', alpha=0.6) # Import sns if palette is desired
        plt.legend(title='Latent Dim', loc='lower right')

    plt.xlabel("Anchors for Rotational Alignment", size = 14)
    plt.ylabel("Subtype Recognition (Mean BA)", size = 14)
    plt.yticks(size=12)
    plt.xticks(size=12)
    plt.grid(color="lightgrey")
    plt.tight_layout()
    
    if save_fig:
        savepath = savepath.replace(".svg", f"{whichfig}.svg")
        dpi = 300
        print(f"Saving Figure 2.2 to {savepath}")
        plt.savefig(savepath, format="svg",bbox_inches="tight", dpi=dpi)

    return fig

def main():
    '''Main function to prepare data and create figure 2.2 (accuracy by number of anchors for rotational alignment).'''
    args = get_args()
    dim_mean_anchor, ovr_mean_anchor = prepare_data_22(jsonpath=args.jsonpath, savestats=args.savestats)
    df = ovr_mean_anchor if args.meanfig else dim_mean_anchor
    create_figure22(df, meanfig=args.meanfig, savepath=args.savepath, save_fig=True)
    

if __name__ == "__main__":
    main()
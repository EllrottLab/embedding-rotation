#!/usr/bin/env python3

import argparse
import pandas as pd
import numpy as np
import os 
import matplotlib.pyplot as plt
np.random.seed(123)

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280],help="Latent dimensions to evaluate.")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/tcga_genesplit_rmsd.{d}.tsv",help="TSV path template (use {d} for dim).")
    parser.add_argument("-of", "--figurepath", type=str, default="../figures/fig24_reconstruction_performance.svg",help="Path to save the figure.")
    parser.add_argument("-ot", "--tablepath", type=str, default="../benchmarking_stats/fig24_reconstruction_performance.tsv",help="Path to save the full table.")
    parser.add_argument("--mode", choices=["table", "figure", "both"], default="both",help="Which outputs to create.")
    parser.add_argument("--save", action="store_true", help="Save the requested outputs to disk.")
    parser.add_argument("--show", action="store_true", help="Show/print the requested outputs.")
    return parser.parse_args()


def prepare_data_24(
        dims:list = [64, 128, 256, 512, 768, 1024, 1280],
        tsvpath:str = "../results/tcga_genesplit_rmsd.{d}.tsv"):
    ''''Prepares the data for Figure 2.4 by creating a DataFrame of mean RMSD values across samples. Please pass the tsv output from Figure_1_pancan_performance.py.'''
    print("\tPreparing data for Figure 2.4...")

    all_samples = []
    for dim in dims:
        path = tsvpath.format(d=dim)
        sample = pd.read_csv(path, sep="\t", index_col=0)
        all_samples.append(sample)

    stacked = np.stack([df.to_numpy() for df in all_samples])
    mean_pr = stacked.mean(axis=(0, 2))
    bw_vals = pd.DataFrame({"Mean RMSD": mean_pr}, index=all_samples[0].index).sort_values("Mean RMSD", ascending=True)
    return bw_vals

def create_table24(
        bw_vals,
        savetable:bool=False,
        seetable:bool=True,
        savepath:str="../benchmarking_stats/fig24_reconstruction_performance.tsv"):
    '''Creates a table summarizing the best and worst reconstruction performance as described in README.md 2.4. Pass the long-format DataFrame from the prepare_data_24 function.'''
    print("\tCreating Table for 2.3...")

    bw = bw_vals.copy()
    bw['Sample'] = bw.index

    if savetable:
        print(f"\tSaving full reconstruction performance table to {savepath}")
        full = bw.sort_values("Mean RMSD", ascending=True).reset_index(drop=True)
        save_dir = os.path.dirname(savepath) or "../benchmarking_stats"
        os.makedirs(save_dir, exist_ok=True)
        full.to_csv(savepath, sep="\t", index=False)

    best = bw.nsmallest(1, 'Mean RMSD').reset_index(drop=True).assign(Model='Best')
    worst = bw.nlargest(1, 'Mean RMSD').reset_index(drop=True).assign(Model='Worst')
    bw_summary = pd.concat([best, worst], ignore_index=True)[['Model','Sample','Mean RMSD']]

    if seetable:
        print("\tBest and Worst Reconstruction Performance:")
        print(bw_summary.to_string(index=False))

    return bw_summary

def create_figure24(
        bw_vals, 
        seefig:bool=True,
        savefig:bool=True,
        savepath:str="../figures/fig24_reconstruction_performance.svg",
        color:str="forestgreen"):
    
    '''Creates a histogram of the mean RMSD values across samples with gridlines and axis lines beneath the bars.'''
    print("\tCreating Figure 2.4...")
    fig, ax = plt.subplots(figsize=(8,5))

    ax.hist(bw_vals["Mean RMSD"],
            color=color,
            bins=20,
            alpha=1,
            zorder=3,
            edgecolor='black',
            linewidth=1.5,
            weights=np.ones(len(bw_vals)) / len(bw_vals))

    ax.grid(True, axis='y', zorder=2, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    ax.set_ylabel("Proportion", size=14)
    ax.tick_params(axis='y', labelsize=12)
    ax.tick_params(axis='x', labelsize=12)
    ax.set_xlabel("Mean RMSD Across Samples", size=14)
    
    fig.tight_layout()

    if seefig:
        plt.show()

    if savefig:
        save_dir = os.path.dirname(savepath)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        dpi = 300
        print(f"\tSaving Figure 2.4 to {savepath}")
        fig.savefig(savepath, format="svg", bbox_inches="tight", dpi=dpi)
    
    plt.close(fig)
        
def main():
    args = get_args()
    bw_vals = prepare_data_24(dims=args.dims, tsvpath=args.tsvpath)

    if args.mode in ("table", "both"):
        bw_summary = create_table24(bw_vals, savetable=args.save, savepath=args.tablepath)
        if args.show:
            print(bw_summary.to_string(index=False))

    if args.mode in ("figure", "both"):
        create_figure24(bw_vals, seefig=args.show, savefig=args.save, savepath=args.figurepath)

if __name__ == "__main__":
    main()
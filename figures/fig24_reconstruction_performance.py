#!/usr/bin/env python3

import argparse
import pandas as pd
import numpy as np
import os 
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280],help="Latent dimensions to evaluate.")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results_single_rmsd/tcga_genesplit_rmsd.{d}.tsv",help="TSV path template (use {d} for dim).")
    parser.add_argument("-of", "--figurepath", type=str, default="../figures/fig24_reconstruction_performance.svg",help="Path to save the figure.")
    parser.add_argument("-ot", "--tablepath", type=str, default="../benchmarking_stats/fig24_reconstruction_performance.tsv",help="Path to save the full table.")
    parser.add_argument("-u", "--umapdata", type=str, default="../data/tcga.tumor.hugo.tsv", help="Path to the data for UMAP (Expecting: tcga.tumor.hugo.tsv or gene_split_<seed>.set<set>.<dim>.model.latent_mu.tsv.")
    parser.add_argument("--mode", choices=["table", "figure", "both"], default="both",help="Which outputs to create.")
    parser.add_argument("--embedded", action="store_true", help="Passing embedded stats rather than raw for UMAP (Ex: gene_split_<seed>.set<set>.<dim>.model.latent_mu.tsv)")
    parser.add_argument("--save", action="store_true", help="Save the requested outputs.")
    parser.add_argument("--show", action="store_true", help="Show/print the requested outputs.")
    return parser.parse_args()


def prepare_data_24(
        dims:list = [64, 128, 256, 512, 768, 1024, 1280],
        tsvpath:str = "../results_single_rmsd/tcga_genesplit_rmsd.{d}.tsv"):
    ''''Prepares the data for Figure 2.4 by creating a DataFrame of mean RMSD values across samples. Please pass the tsv output from Figure_1_pancan_performance.py.'''
    print("Preparing data for Figure 2.4...")

    all_samples = []
    for dim in dims:
        path = tsvpath.format(d=dim)
        sample = pd.read_csv(path, sep="\t", index_col=0)
        all_samples.append(sample)

    stacked = np.stack([df.to_numpy() for df in all_samples])
    mean_pr = stacked.mean(axis=(0, 2))
    rmsd_vals = pd.DataFrame({"Mean RMSD": mean_pr}, index=all_samples[0].index).sort_values("Mean RMSD", ascending=True)
    return rmsd_vals

def create_table24(
        rmsd_vals,
        save_table:bool=False,
        savepath:str="../benchmarking_stats/fig24_reconstruction_performance.tsv"):
    '''Creates a table summarizing the best and worst reconstruction performance as described in README.md 2.4. Pass the long-format DataFrame from the prepare_data_24 function.'''
    print("Creating Table for 2.4...")

    bw = rmsd_vals.copy()
    bw['Sample'] = bw.index

    if save_table:
        print(f"Saving full reconstruction performance table to {savepath}")
        full = bw.sort_values("Mean RMSD", ascending=True).reset_index(drop=True)
        save_dir = os.path.dirname(savepath) or "../benchmarking_stats"
        os.makedirs(save_dir, exist_ok=True)
        full.to_csv(savepath, sep="\t", index=False)

    best = bw.nsmallest(1, 'Mean RMSD').reset_index(drop=True).assign(Model='Best')
    worst = bw.nlargest(1, 'Mean RMSD').reset_index(drop=True).assign(Model='Worst')
    bw_summary = pd.concat([best, worst], ignore_index=True)[['Model','Sample','Mean RMSD']]

    return bw_summary

def create_figure24(
        rmsd_vals, 
        umapdata:str="../data/tcga.tumor.hugo.tsv", # 
        embedded:bool=True,
        save_fig:bool=True,
        savepath:str="../figures/fig24_reconstruction_performance.svg",
        palette:str="coolwarm",
        ax=None, 
        show_colorbar:bool=True):
    
    print("Preparing UMAP data for 2.4...")
    '''Creates UMAPS.'''
    tcga = pd.read_csv(umapdata, sep="\t", index_col=0)
    tcga.index = tcga.index.astype(str).str[:12]

    #if embedded: #latent: gene_split_<seed>.set<set>.<dim>.model.latent_stats.tsv
    #    tcga.drop(columns=[c for c in tcga.columns if c.startswith("std_")], inplace=True) # Should not be necessary

    """
    shared = tcga.index.intersection(rmsd_vals.index)
    combined = tcga.join(rmsd_vals["Mean RMSD"], how = "inner")
    combined = combined.reindex(tcga.loc[shared].index) # Reindex to Match TCGA Order
    reducer = umap.UMAP(random_state=123, n_jobs = 1)
    scaled_no_rmsd = StandardScaler().fit_transform(tcga) # Reindexed Combined to Match TCGA Order 
    embedding = reducer.fit_transform(scaled_no_rmsd)
    """
    
    shared = tcga.index.intersection(rmsd_vals.index)
    tcga = tcga.loc[shared]
    rmsd = rmsd_vals.loc[shared, "Mean RMSD"]
    scaled = StandardScaler().fit_transform(tcga)
    reducer = umap.UMAP(random_state=123, n_jobs=1)
    embedding = reducer.fit_transform(scaled)

    print("Creating Figure 2.4...")

    created_fig = False # Allow paneling into fig if ax passed
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
        created_fig = True
    else:
        fig = ax.figure


    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        #c=combined["Mean RMSD"].values,
        c = rmsd,
        cmap=palette,
        s=1)

    ax.set_xticks([]) # If paneled, hide these
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")

    if show_colorbar: # Add colorbar and labels only if fig is not paneled
        fig.colorbar(sc, ax=ax, label="RMSD")
        ax.tick_params(axis='y', labelsize=12)
        ax.tick_params(axis='x', labelsize=12)
        ax.set_xlabel("UMAP1", size=14)
        ax.set_ylabel("UMAP2", size=14)

    fig.tight_layout()

    if save_fig:
        save_dir = os.path.dirname(savepath)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        dpi = 300
        print(f"Saving Figure 2.4 to {savepath}")
        fig.savefig(savepath, format="svg", bbox_inches="tight", dpi=dpi)
    
    return(fig)

def main():
    args = get_args()
    rmsd_vals = prepare_data_24(dims=args.dims, tsvpath=args.tsvpath)

    if args.mode in ("table", "both"):
        bw_summary = create_table24(rmsd_vals, save_table=args.save, savepath=args.tablepath)
        if args.show:
            print(bw_summary.to_string(index=False))

    if args.mode in ("figure", "both"):
        create_figure24(rmsd_vals, save_fig=args.save, savepath=args.figurepath, umapdata=args.umapdata, embedded=args.embedded)

if __name__ == "__main__":
    main()
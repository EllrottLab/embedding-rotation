#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
np.random.seed(123)  

def get_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Random seeds to evaluate (Ex: 42, 123, 456, 789, 101112).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../models/genesplit/gene_split_{sd}.set{st}.{d}.model.latent_stats.tsv", help="Path to the latent stat .tsv files (Ex: ../models/genesplit/gene_split_{sd}.set{st}.{d}.model.latent_stats.tsv).")
    parser.add_argument("-o", "--savepath", type=str, default="../figures/figEX_latent_stats.svg", help="Path to save the figure (Ex: ../figures/figEX_latent_stats.svg).")
    parser.add_argument("--seefig", action="store_true", help="Show the figure (flag).")
    parser.add_argument("--savefig", action="store_true", help="Save the figure (flag).")
    return parser.parse_args()

def format_data_exp1(
        dims:list = [64, 128, 256, 512, 768, 1024, 1280],
        seeds:list = [42, 123, 456, 789, 101112],
        tsvpath: str = "../models/genesplit/gene_split_{sd}.set{st}.{d}.model.latent_stats.tsv"):

    def sample_plotter_by_group(full_latents, n_per_group=50, random_state=123):
        np.random.seed(random_state)
        sampled_latents = full_latents.groupby(["dim","seed","set"]).apply(lambda g: g.sample(n=min(len(g), n_per_group), replace=False)).reset_index(drop=True)
        return sampled_latents

    dims_list = []
    seed_list = []
    set_list = []
    mu_list = []
    std_list = []

    for dim in dims:
        for seed in seeds:
            for sets in [1, 2]:
                df = pd.read_csv(tsvpath.format(sd = seed, st = sets, d=dim), sep="\t")

                mu_cols = [c for c in df.columns if c.startswith("mu_")]
                std_cols = [c for c in df.columns if c.startswith("std_")]

                mu = df[mu_cols].to_numpy().ravel()
                std = df[std_cols].to_numpy().ravel()

                n = mu.shape[0]

                dims_list.append(np.full(n, dim))
                seed_list.append(np.full(n, seed))
                set_list.append(np.full(n, sets))
                mu_list.append(mu)
                std_list.append(std)

    full_latents = pd.DataFrame({
        "dim": np.concatenate(dims_list),
        "seed": np.concatenate(seed_list),
        "set": np.concatenate(set_list),
        "mu": np.concatenate(mu_list),
        "std": np.concatenate(std_list)})

    #sampled_latents = sample_plotter_by_group(full_latents, n_per_group=100, random_state=123)

    return full_latents

def create_figure_exp1(
        full_latents,
        savepath:str = "../figures/figEX_latent_stats.svg",
        seefig:bool = True, 
        savefig:bool = False):
    
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    sns.stripplot(x="dim", y="mu", data=full_latents, ax=axes[0], color="green", s=1)
    axes[0].axhline(y=0, color="black", linestyle="--")
    axes[0].set_ylabel("Sampled μ", size = 12)
    sns.stripplot(x="dim", y="std", data=full_latents, ax=axes[1], color="blue", s=1)
    axes[1].axhline(y=1, color="black", linestyle="--")
    axes[1].set_ylabel("Sampeld σ", size = 12)
    

    #g = sns.FacetGrid(full_latents, col="dim", col_wrap=4, sharex=False, sharey=False)
    #g.map_dataframe(sns.histplot, x="mu", color="green")

    #plt.show()

    plt.tight_layout()
    if seefig:
        plt.show()

    if savefig:
        dpi = 300
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight", format="svg")

    plt.close()

def main():
    args = get_args()
    sampled_latents = format_data_exp1(dims=args.dims, seeds=args.seeds, tsvpath=args.tsvpath)
    create_figure_exp1(sampled_latents, savepath=args.savepath, seefig=args.seefig, savefig=args.savefig)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3

import argparse
import pandas as pd
import numpy as np
import os
import sys 
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(".."))
from common import outfile_save

def get_args():
    parser = argparse.ArgumentParser(description="Prepares a DataFrame of per-gene mean reconstruction and difference from mean (Across all dims).")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280],help="Latent dimensions to evaluate.")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/gene_split/tcga_genesplit_gene_reconstruction.{d}.tsv", help="Reconstruction tsv path (use {d} for dim, default: ../results/gene_split/tcga_genesplit_gene_reconstruction.{d}.tsv).")
    return parser.parse_args()


def prepare_data_24(dims: list = [64, 128, 256, 512, 768, 1024, 1280], 
                    tsvpath: str = "../results/tcga_genesplit_gene_reconstruction.{d}.tsv",
                    savestats: bool = True):
    
    '''Prepares a DataFrame of per-gene mean reconstruction and difference (Across all dims).'''
    all_dims = []
    for dim in dims:
        path = tsvpath.format(d=dim)
        df = pd.read_csv(path, sep="\t", index_col=0)
        all_dims.append(df["mean_diff"])

    common_idx = all_dims[0].index
    for d in all_dims[1:]:
        common_idx = common_idx.intersection(d.index)
    all_dims = [d.loc[common_idx] for d in all_dims]

    mean_diff = pd.concat(all_dims, axis=1).mean(axis=1)
    result = pd.DataFrame({"mean_diff": mean_diff, "delta": mean_diff - mean_diff.mean()}).sort_values("mean_diff", ascending=True)
    result.index.name = "gene"

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        result.to_csv("../benchmarking_stats/fig24_reconstruction_performance_stats.tsv", sep="\t", index = True)
        print("Saved ../benchmarking_stats/fig24_reconstruction_performance_stats.tsv")

    return result

def main():
    args = get_args()
    result = prepare_data_24(dims=args.dims, tsvpath=args.tsvpath)

if __name__ == "__main__":
    main()
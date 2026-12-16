#!/usr/bin/env python

import os
import shutil
import argparse
import pandas as pd

def get_args():
    parser = argparse.ArgumentParser(description="Merge per-seed (non-standard) cross_modality_curve.py outputs (<resultsdir>/seed_{s}/) into <resultsdir>, the directory read by cross_modality_by_cancer.py/cross_modality_ffnn_vs_rotation.py.")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42,123,456,789,101112], help="Seeds to merge. Each must have a completed seed_{s}/ directory.")
    parser.add_argument("-r", "--resultsdir", type=str, default="../results/cross_modality/", help="Directory containing the seed_{s}/ subdirectories. Merged stats are written here (Default: '../results/cross_modality/').")
    return parser.parse_args()

STATS_FILES = [
    "stats.rppa_nn.tsv", "stats.rna_nn.tsv",
    "stats.rppa_rot.tsv", "stats.rna_rot.tsv",
    "stats.rppa_benchmark.tsv", "stats.rna_benchmark.tsv",
    "stats.rppa_nn_nodecode.tsv", "stats.rna_nn_nodecode.tsv",
    "stats.rppa_rot_nodecode.tsv", "stats.rna_rot_nodecode.tsv",
    "stats.rppa_benchmark_nodecode.tsv", "stats.rna_benchmark_nodecode.tsv"]

def main():
    args = get_args()
    resultsdir = args.resultsdir

    for fname in STATS_FILES: # "seed" is already a column in every file, so merging is a row concat
        per_seed = [pd.read_csv(os.path.join(resultsdir, f"seed_{s}", fname), sep="\t") for s in args.seeds]
        merged = pd.concat(per_seed, ignore_index=True).sort_values("f1") # Same ordering as cross_modality_curve.py output
        outpath = os.path.join(resultsdir, fname)
        merged.to_csv(outpath, sep="\t", index=False)
        print(f"Saved {outpath}")

    outpath = os.path.join(resultsdir, "stats.all_points_rmsd.tsv")
    shutil.copy(os.path.join(resultsdir, f"seed_{args.seeds[0]}", "stats.all_points_rmsd.tsv"), outpath)
    print(f"Saved {outpath}")

if __name__ == "__main__":
    main()

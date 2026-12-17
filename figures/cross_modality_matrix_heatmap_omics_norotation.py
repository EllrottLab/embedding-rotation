#!/usr/bin/env python
#Reference only (not for the paper): the omics RNA/Meth/RPPA/BF-93M matrix with the no-rotation baseline in the off-diagonal cells (diagonal = native BA), plus a CSV with Procrustes, no-rotation and gain per pair.

import argparse
import os

import pandas as pd
from matplotlib.colors import Normalize

import cross_modality_matrix_heatmap_omics as omics_matrix
import cross_modality_matrix_heatmap_bulkformer_norotation as norotation
from cross_modality_matrix_plotting import outfile_arg, BA_RANGE, omics_labels, plot_heatmaps


def get_args():
    parser = argparse.ArgumentParser(description="RNA/Meth/RPPA/BF-93M no-rotation BA matrix and Procrustes-vs-no-rotation table (reference).")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py (must include no_rotation rows for these pairs).")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which rotation condition to compare against no_rotation.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_heatmap_omics_norotation.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", type=outfile_arg, default="./tables/cross_modality_matrix_heatmap_omics_norotation.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat, sd, pair = norotation.build_tables(df, args.condition, order=omics_matrix.MODALITY_ORDER, isect_dim=args.isect_dim)

    print("No-rotation BA matrix (rows = source, cols = target, diagonal = native BA):")
    print(mat.round(3).to_string())
    gain = pair.pivot(index="source", columns="target", values="gain").reindex(index=omics_matrix.MODALITY_ORDER, columns=omics_matrix.MODALITY_ORDER)
    print("\nProcrustes gain over no rotation (rows = source, cols = target):")
    print(gain.round(3).to_string())

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    plot_heatmaps([(mat, sd, "Source")], Normalize(*BA_RANGE, clip=True), (omics_labels(args.isect_dim) | omics_matrix.FIXED_LABELS), "Target", args.outfile)


if __name__ == "__main__":
    main()

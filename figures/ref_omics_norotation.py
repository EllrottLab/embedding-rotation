#!/usr/bin/env python3
#Reference only (not for the paper): fig53's RNA/Meth/RPPA/BF-93M matrix with the no-rotation baseline in the off-diagonal cells (diagonal = native BA), plus a CSV with Procrustes, no-rotation and gain per pair.

import argparse
import os

import pandas as pd
from matplotlib.colors import Normalize

import fig53_crossmod_matrix_omics_ba as f53
import ref_bulkformer_norotation as ref
from crossmod_heatmap import BA_RANGE, omics_labels, plot_heatmaps


def get_args():
    parser = argparse.ArgumentParser(description="RNA/Meth/RPPA/BF-93M no-rotation BA matrix and Procrustes-vs-no-rotation table (reference).")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py (must include no_rotation rows for these pairs).")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which rotation condition to compare against no_rotation.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", default="./svgs/ref_omics_norotation.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", default="./tables/ref_omics_norotation.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat, sd, pair = ref.build_tables(df, args.condition, order=f53.MODALITY_ORDER, isect_dim=args.isect_dim)

    print("No-rotation BA matrix (rows = source, cols = target, diagonal = native BA):")
    print(mat.round(3).to_string())
    gain = pair.pivot(index="source", columns="target", values="gain").reindex(index=f53.MODALITY_ORDER, columns=f53.MODALITY_ORDER)
    print("\nProcrustes gain over no rotation (rows = source, cols = target):")
    print(gain.round(3).to_string())

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    plot_heatmaps([(mat, sd, "Source")], Normalize(*BA_RANGE, clip=True), (omics_labels(args.isect_dim) | f53.FIXED_LABELS), "Target", args.outfile)


if __name__ == "__main__":
    main()

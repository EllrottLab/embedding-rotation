#!/usr/bin/env python
#Combined omics (RNA/Meth/RPPA/BF-93M at the shared dim) and BulkFormer-only BA matrices side by side on one shared color scale and colorbar.

import argparse

import pandas as pd

import cross_modality_matrix_heatmap_bulkformer as bulkformer_matrix
import cross_modality_matrix_heatmap_omics as omics_matrix
from cross_modality_matrix_plotting import outfile_arg, omics_labels, plot_heatmap_row, shared_norm


def get_args():
    parser = argparse.ArgumentParser(description="Omics and BulkFormer cross-modality BA matrices side by side with one shared colorbar.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py.")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which condition column value to use.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA in the omics panel (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_heatmap.svg", help="Output path for figure (None -> No Save).")
    return parser.parse_args()


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat_omics, sd_omics, _, _ = omics_matrix.build_tables(df, args.condition, args.isect_dim)
    mat_bf, sd_bf, _, _ = bulkformer_matrix.build_tables(df, args.condition)

    labels = omics_labels(args.isect_dim) | omics_matrix.FIXED_LABELS | bulkformer_matrix.LABELS
    norm = shared_norm(mat_omics, mat_bf)
    plot_heatmap_row([(mat_omics, sd_omics), (mat_bf, sd_bf)], norm, labels, args.outfile, xtick_rotation=45)


if __name__ == "__main__":
    main()

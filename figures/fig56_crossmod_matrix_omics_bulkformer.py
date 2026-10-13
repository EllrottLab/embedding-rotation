#!/usr/bin/env python3
#Combined fig53 (RNA/Meth/RPPA/BF-93M at the shared dim) and fig52 (BulkFormer-only) BA matrices side by side on one shared color scale and colorbar.

import argparse

import pandas as pd

import fig52_crossmod_matrix_bulkformer_ba as f52
import fig53_crossmod_matrix_omics_ba as f53
from crossmod_heatmap import omics_labels, plot_heatmap_row, shared_norm


def get_args():
    parser = argparse.ArgumentParser(description="Omics (fig53) and BulkFormer (fig52) cross-modality BA matrices side by side with one shared colorbar.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which condition column value to use.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA in the omics panel (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", default="./svgs/fig56_crossmod_matrix_omics_bulkformer.svg", help="Output path for figure (None -> No Save).")
    return parser.parse_args()


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    mat_omics, sd_omics, _, _ = f53.build_tables(df, args.condition, args.isect_dim)
    mat_bf, sd_bf, _, _ = f52.build_tables(df, args.condition)

    labels = omics_labels(args.isect_dim) | f53.FIXED_LABELS | f52.LABELS
    norm = shared_norm(mat_omics, mat_bf)
    plot_heatmap_row([(mat_bf, sd_bf), (mat_omics, sd_omics)], norm, labels, args.outfile, xtick_rotation=45)


if __name__ == "__main__":
    main()

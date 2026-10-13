#!/usr/bin/env python3
#Reference only (not for the paper): fig53's RNA/Meth/RPPA/BF-93M matrix as delta BA (Procrustes transfer BA minus the target's native BA), off-diagonal cells only.

import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

import fig53_crossmod_matrix_omics_ba as f53
from crossmod_heatmap import omics_labels, plot_heatmaps

DELTA_LABEL = "\u0394 Subtype Recognition (Mean BA)"


def get_args():
    parser = argparse.ArgumentParser(description="RNA/Meth/RPPA/BF-93M delta-BA matrix (transfer BA minus target native BA) at the shared dim (reference).")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py.")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which condition column value to use.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", default="./svgs/ref_omics_delta_ba.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", default="./tables/ref_omics_delta_ba.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    _, _, pair, _ = f53.build_tables(df, args.condition, args.isect_dim)

    order = f53.MODALITY_ORDER
    mat = pd.DataFrame(np.nan, index=order, columns=order)
    sd = pd.DataFrame(np.nan, index=order, columns=order)
    for _, r in pair.iterrows():
        mat.loc[r["source"], r["target"]] = r["delta_ba"]
        sd.loc[r["source"], r["target"]] = r["delta_ba_sd"]

    print("Delta BA matrix (transfer BA - target native BA; rows = source, cols = target):")
    print(mat.round(3).to_string())

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    norm = Normalize(vmin=np.nanmin(mat.to_numpy()), vmax=0.0)
    plot_heatmaps([(mat, sd, "Source")], norm, (omics_labels(args.isect_dim) | f53.FIXED_LABELS), "Target", args.outfile, cbar_label=DELTA_LABEL)


if __name__ == "__main__":
    main()

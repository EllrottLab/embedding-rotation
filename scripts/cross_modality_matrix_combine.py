#!/usr/bin/env python
"""Concatenates all per-pair cross_modality_matrix_transform parquet files in a results dir into one table."""
import argparse
from pathlib import Path

import pandas as pd


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--results-dir", type=str, default="../results/crossmod_matrix")
    parser.add_argument("-o", "--outfile", type=str, default=None, help="Default: <results-dir>/crossmod_matrix_results.parquet")
    return parser.parse_args()


def main():
    args = get_args()
    results_dir = Path(args.results_dir)
    outfile = Path(args.outfile) if args.outfile else results_dir / "crossmod_matrix_results.parquet"

    parts = [p for p in results_dir.rglob("*.parquet") if p != outfile and not p.name.startswith("crossmod_matrix_results")]
    if not parts:
        raise SystemExit(f"No per-pair parquet files found in {results_dir}")

    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(outfile, index=False)
    print(f"Combined {len(parts)} files, {len(df)} rows -> {outfile}")


if __name__ == "__main__":
    main()

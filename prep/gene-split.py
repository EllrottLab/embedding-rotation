#!/usr/bin/env python

import argparse
import random
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description=(
			"Read a TSV with samples as rows and genes as columns, randomly split "
			"genes into two sets, and write two output TSV files."))
	parser.add_argument("input_tsv", help="Input TSV file path (samples x genes).")
	parser.add_argument("output_base", help=("Output filename base. This script writes '<base>.set1.tsv' and ""'<base>.set2.tsv'."))
	parser.add_argument("--seed", type=int, default=42, help="Optional random seed for reproducible splits.")
	parser.add_argument("--overlap", type=int, default=0, help="Optional int percentage of overlapping genes between the two sets: 0-100")
	return parser

def split_columns(columns, seed=None, overlap=0):
	'''Randomly split list of columns into two sets, with a specified percentage of overlap.'''
	gene_columns = list(columns)
	rng = random.Random(seed)
	rng.shuffle(gene_columns)

	set_size = len(gene_columns) // 2
	n_shared = round(overlap / 100 * set_size)
	n_unique = set_size - n_shared

	shared = gene_columns[:n_shared]
	genes_set1 = shared + gene_columns[n_shared:n_shared + n_unique]
	if overlap == 0: # Disjoint set2 takes the odd remainder. overlapping sets fixed
		genes_set2 = gene_columns[set_size:]
	else:
		genes_set2 = shared + gene_columns[n_shared + n_unique:n_shared + 2 * n_unique]
	return genes_set1, genes_set2, shared


def main():
	parser = build_parser()
	args = parser.parse_args()

	if not (0 <= args.overlap <= 100):
		parser.error("--overlap must be between 0 and 100.")

	df = pd.read_csv(args.input_tsv, sep="\t", index_col=0)

	if df.shape[1] < 2:
		parser.error("Input TSV must contain at least two gene columns.")

	genes_set1, genes_set2, shared = split_columns(df.columns, seed=args.seed, overlap=args.overlap)

	output_base = Path(args.output_base)
	output_set1 = output_base.parent / f"{output_base.name}.set1.tsv"
	output_set2 = output_base.parent / f"{output_base.name}.set2.tsv"

	df.loc[:, genes_set1].to_csv(output_set1, sep="\t")
	df.loc[:, genes_set2].to_csv(output_set2, sep="\t")

	print(
		f"Wrote {len(genes_set1)} genes to {output_set1} and "
		f"{len(genes_set2)} genes to {output_set2}"
	)

	if shared:
		output_shared = output_base.parent / f"{output_base.name}.shared.tsv"
		with open(output_shared, "w") as f:
			f.write("\n".join(shared) + "\n")
		print(f"Wrote {len(shared)} shared genes to {output_shared}")


if __name__ == "__main__":
	main()
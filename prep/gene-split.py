#!/usr/bin/env python

import argparse
import random
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description=(
			"Read a TSV with samples as rows and genes as columns, randomly split "
			"genes into two sets, and write two output TSV files."
		)
	)
	parser.add_argument(
		"input_tsv",
		help="Input TSV file path (samples x genes).",
	)
	parser.add_argument(
		"output_base",
		help=(
			"Output filename base. This script writes '<base>.set1.tsv' and "
			"'<base>.set2.tsv'."
		),
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
		help="Optional random seed for reproducible splits.",
	)
	return parser


def split_columns(columns, seed=None):
	gene_columns = list(columns)
	rng = random.Random(seed)
	rng.shuffle(gene_columns)
	split_index = len(gene_columns) // 2
	return gene_columns[:split_index], gene_columns[split_index:]


def main():
	parser = build_parser()
	args = parser.parse_args()

	df = pd.read_csv(args.input_tsv, sep="\t", index_col=0)

	if df.shape[1] < 2:
		parser.error("Input TSV must contain at least two gene columns.")

	genes_set1, genes_set2 = split_columns(df.columns, seed=args.seed)

	output_base = Path(args.output_base)
	output_set1 = output_base.parent / f"{output_base.name}.set1.tsv"
	output_set2 = output_base.parent / f"{output_base.name}.set2.tsv"

	df.loc[:, genes_set1].to_csv(output_set1, sep="\t")
	df.loc[:, genes_set2].to_csv(output_set2, sep="\t")

	print(
		f"Wrote {len(genes_set1)} genes to {output_set1} and "
		f"{len(genes_set2)} genes to {output_set2}"
	)


if __name__ == "__main__":
	main()
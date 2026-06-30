#!/usr/bin/env python

import argparse
import pandas as pd


parser = argparse.ArgumentParser()

parser.add_argument("input") # "../../data/brca_metabric/data_mrna_agilent_microarray.txt"
parser.add_argument("output") # "./data/metabric.microarray.tsv"
args = parser.parse_args()

metabric_source_df = pd.read_csv(args.input, sep="\t", index_col=0)
metabric_source_df = metabric_source_df.drop("Entrez_Gene_Id", axis=1).transpose().dropna(axis=1)
metabric_source_df = metabric_source_df.groupby(by=metabric_source_df.columns, axis=1).mean()

metabric_source_df.to_csv(args.output, sep="\t")

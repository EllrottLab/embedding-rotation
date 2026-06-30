#!/usr/bin/env python

import argparse
import pandas as pd


parser = argparse.ArgumentParser()

parser.add_argument("input") # "../../data/brca_metabric/data_clinical_patient.txt"
parser.add_argument("output") # "./data/metabric.pam50.tsv"
args = parser.parse_args()

mb_clinical = pd.read_csv(args.input, sep="\t", index_col=0)[5:]

mb_subtypes = mb_clinical["Pam50 + Claudin-low subtype"].dropna()

mb_subtypes.to_csv(args.output, sep="\t")

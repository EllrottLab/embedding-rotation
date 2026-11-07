#!/usr/bin/env python

import argparse
import json
import os
from glob import glob
import pandas as pd


def get_args():
    parser = argparse.ArgumentParser(description="Build the TCGA RPPA matrix (samples x peptide targets) from per-file GDC RPPA TSVs. -h for help.")
    parser.add_argument("-r", "--rppa_dir", type=str, default="../../data-orig/rppa", help="Directory of per-file RPPA TSVs (Default: ../../data-orig/rppa).")
    parser.add_argument("-f", "--files_json", type=str, default="../../data-orig/files.json", help="GDC files JSON (one record per line) mapping file IDs to sample IDs (Default: ../../data-orig/files.json).")
    parser.add_argument("-o", "--output", type=str, default="../data/rppa.tsv", help="Output TSV path (Default: ../data/rppa.tsv).")
    return parser.parse_args()

args = get_args()

out = {}
for i in sorted(glob(os.path.join(args.rppa_dir, "*.tsv"))):
    n = os.path.basename(i).replace(".tsv", "")
    d = pd.read_csv(i, sep="\t")
    out[n] = d[ ["peptide_target", "protein_expression"]].set_index("peptide_target")["protein_expression"]

df = pd.DataFrame(out).transpose().fillna(0.0)

file_data = []
with open(args.files_json) as handle:
    for line in handle:
        file_data.append(json.loads(line))

file_table = {}
for i in file_data:
    if "platform" in i and i["platform"] == "RPPA":
        file_table[i['id']] = i['submitter_id'][:16]

df = df[ df.index.isin(file_table.keys()) ] # Drop files without a known barcode (otherwise kept under their file ID)
df = df.rename(index=file_table)

#df = df[ ~df.index.duplicated(keep="first") ]
df = df[ ~df.index.map(lambda x:x[:12] ).duplicated(keep="first") ]

df.to_csv(args.output, sep="\t")

#!/usr/bin/env python

import argparse
import json
import os
from glob import glob

import pandas as pd


def get_args():
    parser = argparse.ArgumentParser(description="Build data/rppa.tsv from scrapeRPPA's downloaded files + files.json.")
    parser.add_argument("-r", "--rppa-dir", required=True, help="Directory of per-file RPPA TSVs from gdc-scan.py rppa.")
    parser.add_argument("-f", "--files-json", required=True, help="files.json from gdc-scan.py files.")
    parser.add_argument("-o", "--outfile", required=True, help="Output path for rppa.tsv.")
    return parser.parse_args()


def main():
    args = get_args()

    out = {}
    for path in glob(os.path.join(args.rppa_dir, "*.tsv")):
        name = os.path.basename(path).replace(".tsv", "")
        d = pd.read_csv(path, sep="\t")
        out[name] = d[["peptide_target", "protein_expression"]].set_index("peptide_target")["protein_expression"]
    df = pd.DataFrame(out).transpose().fillna(0.0)

    file_data = []
    with open(args.files_json) as handle:
        for line in handle:
            file_data.append(json.loads(line))

    file_table = {}
    for i in file_data:
        if i.get("platform") == "RPPA":
            file_table[i["id"]] = i["submitter_id"][:16]
    df = df.rename(index=file_table)

    # one row per patient: drop duplicate samples, keeping the first
    df = df[~df.index.map(lambda x: x[:12]).duplicated(keep="first")]

    df.to_csv(args.outfile, sep="\t")
    print(f"wrote {df.shape[0]} patients x {df.shape[1]} proteins -> {args.outfile}")


if __name__ == "__main__":
    main()

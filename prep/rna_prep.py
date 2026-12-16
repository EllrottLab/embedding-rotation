#!/usr/bin/env python

import argparse
import json
import os
from glob import glob

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"


def get_args():
    parser = argparse.ArgumentParser(description="Build tcga.tumor.hugo.tsv / tcga.normal.hugo.tsv from GDC STAR-Counts RNA-Seq files + files.json (BMEG-free alternative to tcga-rna-fetch-convert.py).")
    parser.add_argument("-r", "--rna-dir", required=True, help="Directory of per-file STAR-Counts TSVs from gdc-scan.py expression.")
    parser.add_argument("-f", "--files-json", required=True, help="files.json from gdc-scan.py files.")
    parser.add_argument("--hgnc", default=None, help="Path to hgnc_complete_set.txt (downloaded automatically next to it if missing).")
    parser.add_argument("-o", "--outdir", required=True, help="Output directory for tcga.tumor.hugo.tsv / tcga.tumor.ensembl.tsv / tcga.normal.hugo.tsv.")
    return parser.parse_args()


def load_file_table(files_json):
    """file_id -> (12-char patient barcode, sample_type), restricted to RNA-Seq records."""
    table = {}
    with open(files_json) as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("experimental_strategy") != "RNA-Seq":
                continue
            try:
                sample = row["cases"][0]["samples"][0]
                barcode = sample["portions"][0]["analytes"][0]["aliquots"][0]["submitter_id"][:12]
                sample_type = sample["sample_type"]
            except (KeyError, IndexError):
                continue
            table[row["id"]] = (barcode, sample_type)
    return table


def read_tpm(path):
    """One GDC STAR-Counts gene quantification file -> (gene_ids, tpm_values) numpy arrays,
    protein-coding genes only. Plain arrays, not a Series: a Series carries its own full
    gene-id index, and storing one of those per sample (instead of one shared array) is what
    blew past 32GB across ~9,500 samples."""
    df = pd.read_csv(path, sep="\t", skiprows=1, usecols=["gene_id", "gene_type", "tpm_unstranded"])
    df = df[df["gene_type"] == "protein_coding"]
    gene_ids = df["gene_id"].str.split(".").str[0].to_numpy()
    return gene_ids, df["tpm_unstranded"].to_numpy()


def main():
    args = get_args()
    os.makedirs(args.outdir, exist_ok=True)

    hgnc_path = args.hgnc or os.path.join(args.outdir, "hgnc_complete_set.txt")
    if not os.path.exists(hgnc_path):
        print("Downloading HGNC complete set...")
        resp = requests.get(HGNC_URL, timeout=60)
        resp.raise_for_status()
        with open(hgnc_path, "wb") as handle:
            handle.write(resp.content)

    file_table = load_file_table(args.files_json)

    tumor, normal = {}, {}
    shared_gene_ids = None
    paths = glob(os.path.join(args.rna_dir, "*.tsv"))
    for path in tqdm(paths, desc="Reading STAR-Counts files"):
        file_id = os.path.basename(path).replace(".tsv", "")
        if file_id not in file_table:
            continue
        barcode, sample_type = file_table[file_id]
        gene_ids, values = read_tpm(path)
        if shared_gene_ids is None:
            shared_gene_ids = gene_ids
        elif not np.array_equal(gene_ids, shared_gene_ids):
            raise SystemExit(f"{path}: gene_id ordering differs from the first file -- GDC pipeline/annotation version mismatch, needs investigation")
        if sample_type == "Primary Tumor":
            tumor[barcode] = values
        elif sample_type == "Solid Tissue Normal":
            normal[barcode] = values

    tumor_df = pd.DataFrame.from_dict(tumor, orient="index", columns=shared_gene_ids)
    tumor_df = tumor_df[~tumor_df.index.duplicated(keep="first")]
    tumor_df.round(5).to_csv(os.path.join(args.outdir, "tcga.tumor.ensembl.tsv"), sep="\t")

    hgnc = pd.read_csv(hgnc_path, sep="\t")
    hgnc_ensembl = hgnc[hgnc["locus_group"] == "protein-coding gene"][["symbol", "ensembl_gene_id"]]
    ensembl2hugo = pd.Series(hgnc_ensembl["symbol"].values, index=hgnc_ensembl["ensembl_gene_id"]).to_dict()

    tumor_hugo = tumor_df.rename(columns=ensembl2hugo)
    tumor_hugo = tumor_hugo.drop(columns=tumor_hugo.columns[tumor_hugo.columns.map(lambda x: x.startswith("ENSG"))])
    tumor_hugo.round(5).to_csv(os.path.join(args.outdir, "tcga.tumor.hugo.tsv"), sep="\t")
    print(f"wrote {tumor_hugo.shape[0]} tumor patients x {tumor_hugo.shape[1]} genes -> tcga.tumor.hugo.tsv")

    normal_df = pd.DataFrame.from_dict(normal, orient="index", columns=shared_gene_ids)
    normal_df = normal_df[~normal_df.index.duplicated(keep="first")]
    normal_hugo = normal_df.rename(columns=ensembl2hugo)
    normal_hugo = normal_hugo.drop(columns=normal_hugo.columns[normal_hugo.columns.map(lambda x: x.startswith("ENSG"))])
    normal_hugo.round(5).to_csv(os.path.join(args.outdir, "tcga.normal.hugo.tsv"), sep="\t")
    print(f"wrote {normal_hugo.shape[0]} normal patients x {normal_hugo.shape[1]} genes -> tcga.normal.hugo.tsv")


if __name__ == "__main__":
    main()

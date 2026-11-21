#!/usr/bin/env python

from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import common
import torch
import argparse
import embkit.models.vae

DATA_LOADERS = {
    "tcga_rna":      ("TCGA-RNA-AE",  "tcga.rna",     common.load_tcga_rna),
    "tcga_meth":     ("TCGA-METH-AE", "tcga.hm450",   common.load_tcga_meth),
    "tcga_rppa":     ("TCGA-RPPA-AE", "tcga.rppa",    common.load_tcga_rppa),
    "metabric_rna":  ("META-RNA-AE",  "metabric.rna", common.load_metabric_rna)} # (model name, output name, loader)

ISECT_KEYS = {"tcga_rna", "tcga_meth", "tcga_rppa"}

def get_args():
    parser = argparse.ArgumentParser(description="Embed data with a trained model and write the embeddings to a TSV. -h for help.")
    parser.add_argument("-s", "--data", type=str, default="tcga_rna", choices=list(DATA_LOADERS), help="Dataset/modality to embed (Default: tcga_rna).")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models directory")
    parser.add_argument("-o", "--outdir", type=str, default="../results", help="Output directory to write the embeddings TSV to.")
    parser.add_argument("-i", "--intersect", type=str, default=None, help="For tcga_rna/tcga_meth/tcga_rppa: path to a newline-delimited sample ID file (build_tcga_isect_index.py) to subset to.")
    return parser.parse_args()

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32

    model_name, outname, load_data = DATA_LOADERS[args.data]
    if args.intersect and args.data in ISECT_KEYS:
        with open(args.intersect) as f:
            isect_ids = f.read().splitlines()
        data = load_data().loc[isect_ids]
    else:
        data = load_data()

    model = factory.load(f"{args.models_dir}/{model_name}-{args.dim}.model", device=device, dtype=dtype)
    model.eval()

    with torch.no_grad():
        embedded = tensor_dataframe(model.encode(dataframe_tensor(data, device=device, dtype=dtype)), index=data.index)

    os.makedirs(args.outdir, exist_ok=True)
    suffix = ".isect" if args.intersect and args.data in ISECT_KEYS else ""
    outpath = f"{args.outdir}/{outname}{suffix}.{args.dim}.embeddings.tsv"
    embedded.to_csv(outpath, sep="\t")
    print(f"Saved embeddings as {outpath}")

if __name__ == "__main__":
    __main__()

#!/usr/bin/env python
"""
Runs the pretrained BulkFormer-93M model (github.com/KangBoming/BulkFormer) over the
TCGA HUGO gene-expression matrix to produce sample-level 512-dim embeddings, comparable
in shape to the autoencoder embeddings in data/tcga.rna_tumor.512.embeddings.tsv.

Requires external/BulkFormer to be cloned, with its checkpoint and Zenodo resource
files (G_tcga.pt, G_tcga_weight.pt, esm2_feature_concat.pt, interested_gene_list.pt,
bulkformer_gene_info.csv) present under external/BulkFormer/{model,data}/.
"""

import argparse
import os
import sys
import time
from collections import OrderedDict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BF_DIR = os.path.join(REPO_ROOT, "external", "BulkFormer")
sys.path.insert(0, BF_DIR)

from torch_geometric.typing import SparseTensor  # noqa: E402
from utils.BulkFormer import BulkFormer  # noqa: E402

MODEL_PARAMS = {
    "37M": {'dim': 128, "bins": 0, "gb_repeat": 1, "p_repeat": 1, 'bin_head': 12, 'full_head': 8, 'gene_length': 20010},
    "50M": {'dim': 256, "bins": 0, "gb_repeat": 1, "p_repeat": 2, 'bin_head': 12, 'full_head': 8, 'gene_length': 20010},
    "93M": {'dim': 512, "bins": 0, "gb_repeat": 1, "p_repeat": 6, 'bin_head': 12, 'full_head': 8, 'gene_length': 20010},
    "127M": {'dim': 640, "bins": 0, "gb_repeat": 1, "p_repeat": 8, 'bin_head': 12, 'full_head': 8, 'gene_length': 20010},
    "147M": {'dim': 640, "bins": 0, "gb_repeat": 1, "p_repeat": 12, 'bin_head': 12, 'full_head': 8, 'gene_length': 20010},
}
CHECKPOINT_NAME = {
    "37M": "bulkformer_37M.pt",
    "50M": "bulkformer_50M.pt",
    "93M": "bulkformer_93M.pt",
    "127M": "bulkformer_127M.pt",
    "147M": "bulkformer_147M.pt",
}


def main_gene_selection(X_df, gene_list):
    """From BulkFormer's bulkformer_extract_feature.ipynb: pads missing genes with -10."""
    to_fill_columns = list(set(gene_list) - set(X_df.columns))
    padding_df = pd.DataFrame(np.full((X_df.shape[0], len(to_fill_columns)), -10),
                               columns=to_fill_columns, index=X_df.index)
    X_df = pd.concat([X_df, padding_df], axis=1)[gene_list]
    var = pd.DataFrame(index=X_df.columns)
    var['mask'] = [1 if c in to_fill_columns else 0 for c in X_df.columns]
    return X_df, to_fill_columns, var


def load_bulkformer(scale, device):
    params = dict(MODEL_PARAMS[scale])
    graph = torch.load(os.path.join(BF_DIR, "data/G_tcga.pt"), map_location="cpu", weights_only=False)
    weights = torch.load(os.path.join(BF_DIR, "data/G_tcga_weight.pt"), map_location="cpu", weights_only=False)
    params['graph'] = SparseTensor(row=graph[1], col=graph[0], value=weights).t().to(device)
    params['gene_emb'] = torch.load(os.path.join(BF_DIR, "data/esm2_feature_concat.pt"), map_location="cpu", weights_only=False)

    model = BulkFormer(**params).to(device)
    ckpt = torch.load(os.path.join(BF_DIR, "model", CHECKPOINT_NAME[scale]), map_location="cpu", weights_only=False)
    state = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in ckpt.items())
    model.load_state_dict(state)
    model.eval()
    return model


def prepare_input(tcga_hugo_df, gene_info):
    """HUGO symbols -> Ensembl IDs, log1p(TPM), pad to the full 20010-gene vocabulary.

    tcga.tumor.hugo.tsv values are already TPM (row sums over this protein-coding subset
    are ~9.2e5, consistent with TPM restricted to non-dropped genes), so we skip BulkFormer's
    normalize_data() raw-count->TPM step and go straight to log1p.
    """
    sym2ens = dict(zip(gene_info['gene_symbol'], gene_info['ensg_id']))
    df = tcga_hugo_df.rename(columns=sym2ens)
    df = df.loc[:, df.columns.isin(gene_info['ensg_id'])]
    df = df.loc[:, ~df.columns.duplicated()]

    log_tpm = np.log1p(df)
    gene_list = gene_info['ensg_id'].tolist()
    input_df, to_fill, var = main_gene_selection(log_tpm, gene_list)
    mask_prob = float((var['mask'] == 1).mean())
    return input_df, mask_prob


def extract_sample_embeddings(model, input_df, mask_prob, interested_idx, device, batch_size):
    """Sample-level embedding: mean-pool per-gene states over `interested_idx`, then drop
    the 3 trailing auxiliary scalars (mask ratio / mean expr / nonzero ratio) that
    BulkFormer.forward appends to every gene token -- they're constant across genes, so
    keeping them would just tack 3 duplicate columns onto every sample's true 512-dim state.
    """
    all_emb = []
    x_all = torch.tensor(input_df.values, dtype=torch.float32)
    with torch.no_grad():
        for start in tqdm(range(0, len(input_df), batch_size), desc="BulkFormer inference"):
            xb = x_all[start:start + batch_size].to(device)
            gene_emb = model(xb, mask_prob=mask_prob, output_expr=False)
            gene_emb = gene_emb.numpy() if device.type == "cpu" else gene_emb.cpu().numpy()
            pooled = gene_emb[:, interested_idx, :].mean(axis=1)
            all_emb.append(pooled[:, :-3])
    return np.concatenate(all_emb, axis=0)


def get_args():
    p = argparse.ArgumentParser(description="Generate BulkFormer sample-level embeddings for TCGA RNA.")
    p.add_argument("--scale", default="93M", choices=list(MODEL_PARAMS), help="BulkFormer checkpoint scale (default: 93M, 512-dim).")
    p.add_argument("--rna", default=os.path.join(REPO_ROOT, "data/tcga.tumor.hugo.tsv"), help="Path to TCGA HUGO expression TSV.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("-o", "--outdir", default=os.path.join(REPO_ROOT, "data"))
    p.add_argument("--limit", type=int, default=None, help="Only embed the first N samples (for smoke-testing).")
    return p.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(os.cpu_count())

    print(f"Loading BulkFormer-{args.scale}...")
    model = load_bulkformer(args.scale, device)

    print(f"Loading {args.rna}...")
    tcga = pd.read_csv(args.rna, sep="\t", index_col=0, nrows=args.limit)
    tcga = tcga.rename(index=lambda x: x[:12])
    tcga = tcga.loc[~tcga.index.duplicated(keep="first")]

    gene_info = pd.read_csv(os.path.join(BF_DIR, "data/bulkformer_gene_info.csv"))
    input_df, mask_prob = prepare_input(tcga, gene_info)
    print(f"{input_df.shape[0]} samples, {input_df.shape[1]} genes, mask_prob={mask_prob:.4f}")

    interested_idx = torch.load(os.path.join(BF_DIR, "data/interested_gene_list.pt"), weights_only=False)

    t0 = time.time()
    emb = extract_sample_embeddings(model, input_df, mask_prob, interested_idx, device, args.batch_size)
    print(f"Extracted {emb.shape} in {time.time() - t0:.1f}s")

    os.makedirs(args.outdir, exist_ok=True)
    outpath = os.path.join(args.outdir, f"tcga.rna_tumor.bulkformer{args.scale.lower()}.embeddings.tsv")
    pd.DataFrame(emb, index=input_df.index).to_csv(outpath, sep="\t")
    print(f"Saved embeddings as {outpath}")


if __name__ == "__main__":
    main()

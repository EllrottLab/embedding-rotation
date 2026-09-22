#!/usr/bin/env python
#TESTING
import os
import sys
sys.path.append(os.path.abspath(".."))
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import common
from embkit import dataframe_tensor, get_device
from embkit import factory
import embkit.models.vae
from embkit.align import procrustes_scale_centered
import embkit.models.vae.vae

BASEDIR = Path(__file__).parent

device = get_device()
dtype = torch.float32


def get_args():
    parser = argparse.ArgumentParser(description="Compare direct vs. RNA-intermediate rppa->meth Procrustes transforms, in latent space, across seeds.")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models directory")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Random seeds for anchor sampling (default: 42 123 456 789 101112).")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Latent dimension (default: 512).")
    parser.add_argument("-a", "--anchors", type=int, default=512, help="Number of anchors for Procrustes alignment (default: 400).")
    parser.add_argument("-o", "--output_dir", type=str, default="../results/scalar_hop_comparison/scalar_k", help="Directory to save results.")
    return parser.parse_args()

def rotate(embedded, R, k, x, y):
    R = torch.tensor(R, dtype=dtype).to(device)
    k = torch.tensor(k, dtype=dtype).to(device)
    x = torch.tensor(x, dtype=dtype).to(device)
    y = torch.tensor(y, dtype=dtype).to(device)
    return (torch.matmul(embedded - x, R) * k) + y

def per_sample_rmsd(a_df, b_df):
    return [common.rmsd(a_df.iloc[i].values, b_df.iloc[i].values) for i in range(a_df.shape[0])]

def main():
    args = get_args()
    anchors = args.anchors
    dim = args.dim
    out_dir = BASEDIR / args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap = common.load_tcga_all()

    rna_model = factory.load(f"{args.models_dir}/tcga.rna_tumor.{dim}.model", device=device, dtype=dtype)
    rna_model.to(device)
    rna_model.eval()

    meth_model = factory.load(f"{args.models_dir}/tcga.hm450_tumor.{dim}.model", device=device, dtype=dtype)
    meth_model.to(device)
    meth_model.eval()

    rppa_model = factory.load(f"{args.models_dir}/tcga.rppa_tumor.{dim}.model", device=device, dtype=dtype)
    rppa_model.to(device)
    rppa_model.eval()

    with torch.no_grad():
        rna_embedded = rna_model.encode(dataframe_tensor(rna))
        meth_embedded = meth_model.encode(dataframe_tensor(meth))
        rppa_embedded = rppa_model.encode(dataframe_tensor(rppa))

    pc_cols = [f"PC{i}" for i in range(dim)]
    meth_embedded_df = pd.DataFrame(meth_embedded.cpu().numpy(), index=meth.index, columns=pc_cols)

    all_distances = []

    for seed in args.seeds:
        print(f"Seed {seed}")
        np.random.seed(seed)
        alignSet = np.random.choice(len(rppa_embedded), anchors, replace=False)
        heldout_mask = np.ones(len(rppa_embedded), dtype=bool)
        heldout_mask[alignSet] = False

        # 1. Direct: rppa -> meth
        R_direct, k_direct, x_direct, y_direct, _ = procrustes_scale_centered(rppa_embedded[alignSet].cpu().numpy(), meth_embedded[alignSet].cpu().numpy())
        rppa_meth_direct = rotate(rppa_embedded, R_direct, k_direct, x_direct, y_direct)

        R_rppa_rna, k_rppa_rna, x_rppa_rna, y_rppa_rna, _ = procrustes_scale_centered(rppa_embedded[alignSet].cpu().numpy(), rna_embedded[alignSet].cpu().numpy())
        rppa_rna = rotate(rppa_embedded, R_rppa_rna, k_rppa_rna, x_rppa_rna, y_rppa_rna)

        # 2. Second hop rotation FROM already-transformed rppa_rna
        R_transformedhop, k_transformedhop, x_transformedhop, y_transformedhop, _ = procrustes_scale_centered(rppa_rna[alignSet].cpu().numpy(), meth_embedded[alignSet].cpu().numpy())
        rppa_rna_meth_transformedhop = rotate(rppa_rna, R_transformedhop, k_transformedhop, x_transformedhop, y_transformedhop)

        # 3. Second hop rotation FROM original rna, applied to rppa_rna
        R_originalhop, k_originalhop, x_originalhop, y_originalhop, _ = procrustes_scale_centered(rna_embedded[alignSet].cpu().numpy(), meth_embedded[alignSet].cpu().numpy())
        rppa_rna_meth_originalhop = rotate(rppa_rna, R_originalhop, k_originalhop, x_originalhop, y_originalhop)

        transforms = {
            "direct": rppa_meth_direct,
            "transformed_hop": rppa_rna_meth_transformedhop,
            "original_hop": rppa_rna_meth_originalhop}

        seed_distances = pd.DataFrame({"seed": seed, "sample": rppa.index[heldout_mask]})
        for name, transformed in transforms.items():
            transformed_df = pd.DataFrame(transformed.cpu().numpy(), index=rppa.index, columns=pc_cols)
            transformed_df.to_csv(out_dir / f"rppa_meth_{name}.seed{seed}.csv")
            # Anchors excluded: they were used to fit the rotation, so their RMSD would be in-sample.
            seed_distances[f"dist_{name}"] = per_sample_rmsd(transformed_df[heldout_mask], meth_embedded_df[heldout_mask])

        all_distances.append(seed_distances)

    distances_df = pd.concat(all_distances, ignore_index=True)
    distances_df = distances_df[["seed", "sample", "dist_direct", "dist_transformed_hop", "dist_original_hop"]]
    distances_df.to_csv(out_dir / "distances.csv", index=False)

if __name__ == "__main__":
    main()
#!/usr/bin/env python

# Generates betascan set A latent mu TSVs read by figures/gene_split_by_beta.py, for downloaded models (train-vae writes during building).
# Matches the training-time files to float32 precision (~1e-6), not bit-exact, due to GPU/batching nondeterminism; active-unit counts are identical.

from embkit import dataframe_tensor, get_device, factory
import sys
import os
sys.path.append(os.path.abspath(".."))
import common
import torch
import argparse
import pandas as pd
import embkit.models.vae

def get_args():
    parser = argparse.ArgumentParser(description="Encode each betascan gene split set 1 with its TCGA-SETA VAE and write the latent mu TSV. -h for help.")
    parser.add_argument("-b", "--betas", nargs="+", type=str, default=["0", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1", "1"], help="Beta values (Ex: 0 1e-6 1e-5).")
    parser.add_argument("-s", "--seeds", nargs="+", type=str, default=["42", "123", "456", "789", "101112"], help="Gene split seeds (Ex: 123 456).")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Latent dimension of the betascan models (Default: 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/betascan", help="Path to betascan models and gene split files.")
    parser.add_argument("-o", "--outdir", type=str, default="../models/betascan", help="Output directory for the latent mu TSVs.")
    return parser.parse_args()

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    os.makedirs(args.outdir, exist_ok=True)

    for seed in args.seeds:
        names = {beta: f"TCGA-SETA-RNA-VAE-{args.dim}-{seed}-B{beta}.model" for beta in args.betas}
        todo = [beta for beta, name in names.items() if not os.path.exists(f"{args.outdir}/{name}.latent_mu.tsv")]
        if not todo:
            continue

        df = common.load_expminmax_df(f"{args.models_dir}/gene_split_{seed}.set1.tsv") # Same normalization as train-vae
        x = dataframe_tensor(df, device=device, dtype=dtype)
        for beta in todo:
            model = factory.load(f"{args.models_dir}/{names[beta]}", device=device, dtype=dtype)
            model.eval()
            with torch.no_grad():
                mu = model.encode(x).cpu().numpy()
            outpath = f"{args.outdir}/{names[beta]}.latent_mu.tsv"
            pd.DataFrame(mu, index=df.index, columns=[f"mu_{i}" for i in range(mu.shape[1])]).to_csv(outpath, sep="\t")
            print(f"Saved latent mu as {outpath}")
            del model

if __name__ == "__main__":
    __main__()

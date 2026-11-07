#!/usr/bin/env python

import json
import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(".."))
import common
import torch
import argparse
from pathlib import Path
from embkit import dataframe_tensor, get_device
from embkit import factory
from embkit.align import procrustes_scale_centered
import embkit.models.vae.vae
from sklearn.model_selection import StratifiedKFold

BASEDIR = Path(__file__).parent
device = get_device()
dtype = torch.float32

def get_args():
    parser = argparse.ArgumentParser(description="Beta-VAE regularization scan: nodecode subtype recognition and RMSD vs beta, reusing Figure_1_pancan_performance.py's methodology.")
    parser.add_argument("-b", "--betas", nargs="+", type=str, default=["0", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1", "1"], help="Beta values to evaluate (Ex: 0 1e-6 1e-5).")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Latent dimension of the beta-scan models (default: 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/betascan", help="Path to beta-scan model directory")
    parser.add_argument("-g", "--genesplit_dir", type=str, default="../models/genesplit", help="Path to genesplit data directory (gene_split_{seed}.set{1,2}.tsv)")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Seeds to evaluate (Ex: 123 456).")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors to use for Procrustes alignment (default: 400).")
    parser.add_argument("-o", "--output_dir", type=str, default="../results/beta_scan", help="Directory to save results (default: ../results/beta_scan).")
    return parser.parse_args()

def main():
    args = get_args()
    dim = args.dim
    os.makedirs(BASEDIR / args.output_dir, exist_ok=True)
    tcgaTypes = common.load_tcga_types() # Load Once

    mapping = {}
    for seed in args.seeds:
        name = f"gene_split_{seed}"
        pathbase = [Path(args.genesplit_dir) / f"{name}.set{s}.tsv" for s in ["1", "2"]]
        missing = [p for p in pathbase if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Expected files not found for {name}: {missing}")

        mapping[str(seed)] = pathbase

    nodecode_beta_results = {beta: {} for beta in args.betas}
    beta_rmsd_results = {beta: {} for beta in args.betas}

    for seed_i, (seed, pathbase) in enumerate(mapping.items(), 1):
        print(f"Running seed {seed} ({seed_i}/{len(mapping)})")
        name = f"gene_split_{seed}" # Model files keep the gene_split_ prefix
        rand_seed = int(seed)
        np.random.seed(rand_seed)

        df1 = common.load_expminmax_df(pathbase[0]).rename(index=lambda x:x[:12])
        df2 = common.load_expminmax_df(pathbase[1]).rename(index=lambda x:x[:12])
        isect = tcgaTypes.index.intersection(df1.index)
        df1 = df1.loc[isect] # Only want common between dfs and TCGA
        df2 = df2.loc[isect]

        df1Tensor = dataframe_tensor(df1).to(device)
        df2Tensor = dataframe_tensor(df2).to(device)

        tcgaTypes = tcgaTypes[isect]
        tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
        tissues = tissueMap.unique()
        full_pool = df1.index 

        n_splits = 5 # KICH 5 Sample
        folds_by_tissue = {}
        train_pool_by_fold = [pd.Index([]) for _ in range(n_splits)]
        test_pool_by_fold = [pd.Index([]) for _ in range(n_splits)]
        for t in tissues:
            curSet = tissueMap[tissueMap == t].index
            kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rand_seed)
            tissue_folds = list(kf.split(curSet, tcgaTypes[curSet]))
            folds_by_tissue[t] = tissue_folds
            for fold_i, (train, test) in enumerate(tissue_folds):
                train_pool_by_fold[fold_i] = train_pool_by_fold[fold_i].union(curSet[train])
                test_pool_by_fold[fold_i] = test_pool_by_fold[fold_i].union(curSet[test])

        for beta_i, beta in enumerate(args.betas, 1):
            print(f"\tRunning beta {beta} ({beta_i}/{len(args.betas)})")
            model1 = factory.load( Path(args.models_dir) / f"{name}.set1.{beta}.{dim}.model", device=device )
            model1._sampling = False # Deterministic. Should be set to False with eval (PR#62)
            model1.eval()

            model2 = factory.load( Path(args.models_dir) / f"{name}.set2.{beta}.{dim}.model", device=device )
            model2._sampling = False
            model2.eval()

            with torch.no_grad():
                df1Embedded = model1.encode( df1Tensor )
                df2Embedded = model2.encode( df2Tensor )

            pc_cols = [f"PC{i}" for i in range(df1Embedded.shape[1])]

            df1_rotated_frames = []
            df1_rotated_decoded_frames = []
            for fold_i in range(n_splits):
                anchor_samples = np.random.choice(train_pool_by_fold[fold_i], args.anchors, replace=False)
                anchor_pos = full_pool.get_indexer(anchor_samples)
                R_fold, k_fold, x_fold, y_fold, _ = procrustes_scale_centered(df1Embedded[anchor_pos].cpu().numpy(), df2Embedded[anchor_pos].cpu().numpy())
                x_fold = torch.tensor(x_fold, dtype=dtype).to(device)
                y_fold = torch.tensor(y_fold, dtype=dtype).to(device)
                rotated = (torch.matmul(df1Embedded - x_fold, torch.tensor(R_fold, dtype=dtype).to(device)) * torch.tensor(k_fold, dtype=dtype).to(device)) + y_fold
                df1_rotated_frames.append(pd.DataFrame(rotated.cpu().numpy(), index=df1.index, columns=pc_cols))
                with torch.no_grad():
                    df1_rotated_decoded_frames.append(pd.DataFrame(model2.decoder(rotated).cpu().numpy(), index=df1.index, columns=df2.columns))

            df1EmbeddedRotatedDF_heldout = pd.concat(
                [df1_rotated_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotatedDecoded_heldout = pd.concat(
                [df1_rotated_decoded_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]

            with torch.no_grad():
                df1EmbeddedDecoded = pd.DataFrame(model1.decoder(df1Embedded).cpu().numpy(), index=df1.index, columns=df1.columns)
                df2EmbeddedDecoded = pd.DataFrame(model2.decoder(df2Embedded).cpu().numpy(), index=df2.index, columns=df2.columns)
                df1EmbeddedDF = pd.DataFrame(df1Embedded.cpu().numpy(), index=df1.index, columns=pc_cols)
                df2EmbeddedDF = pd.DataFrame(df2Embedded.cpu().numpy(), index=df2.index, columns=pc_cols)

            results = {}
            for t in tissues:
                curSet = tissueMap[tissueMap == t].index
                r = common.sample_train_transfer_common_pc(df2EmbeddedDF, tcgaTypes, curSet, folds_by_tissue[t], df1_rotated_frames, rand_seed)
                results[t] = r
            nodecode_beta_results[beta][seed] = results

            del model1, model2 # CLEAR MEM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            recon_rmsd_source = [common.rmsd(df1.iloc[i].values, df1EmbeddedDecoded.iloc[i].values) for i in range(df1.shape[0])]
            transform_rmsd = [common.rmsd(df2.iloc[i].values, df1EmbeddedRotatedDecoded_heldout.iloc[i].values) for i in range(df2.shape[0])] # Standard
            alignment_rmsd = [common.rmsd(df2EmbeddedDF.iloc[i].values, df1EmbeddedRotatedDF_heldout.iloc[i].values) for i in range(df2.shape[0])] # Nodecode
            decoded_alignment_rmsd = [common.rmsd(df2EmbeddedDecoded.iloc[i].values, df1EmbeddedRotatedDecoded_heldout.iloc[i].values) for i in range(df2.shape[0])]
            recon_rmsd_target = [common.rmsd(df2.iloc[i].values, df2EmbeddedDecoded.iloc[i].values) for i in range(df2.shape[0])]

            beta_rmsd_results[beta][seed] = pd.DataFrame({
                "recon_rmsd_source": recon_rmsd_source,
                "transform_rmsd": transform_rmsd,
                "alignment_rmsd": alignment_rmsd,
                "decoded_alignment_rmsd": decoded_alignment_rmsd,
                "recon_rmsd_target": recon_rmsd_target},
                index=df2.index)

    for beta in args.betas:
        json_path = BASEDIR / f"{args.output_dir}/betascan_nodecode.{beta}.json"
        with open(json_path, "wt") as handle:
            json.dump(nodecode_beta_results[beta], handle)
        print(f"Saved {json_path}")

        all_rmsd_data = []
        for seed_name, rmsd_df in beta_rmsd_results[beta].items():
            rmsd_df_copy = rmsd_df.copy()
            rmsd_df_copy['beta'] = beta
            rmsd_df_copy['seed'] = seed_name
            rmsd_df_copy['sample'] = rmsd_df_copy.index
            all_rmsd_data.append(rmsd_df_copy)

        final_rmsd_df = pd.concat(all_rmsd_data, ignore_index=True)
        final_rmsd_df = final_rmsd_df[['beta', 'seed', 'sample', 'recon_rmsd_source', 'transform_rmsd', 'alignment_rmsd', 'decoded_alignment_rmsd', 'recon_rmsd_target']]
        rmsd_path = BASEDIR / f"{args.output_dir}/betascan_rmsd.{beta}.tsv"
        final_rmsd_df.to_csv(rmsd_path, sep="\t", index=False)
        print(f"Saved {rmsd_path}")

if __name__ == "__main__":
    main()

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
from embkit.align import procrustes_scale
from sklearn.model_selection import StratifiedKFold
import embkit.models.vae.vae

BASEDIR = Path(__file__).parent
device = get_device()
dtype=torch.float32

def get_args():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/genesplit", help="Path to models/data directory")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Seeds to evaluate (Ex: 123 456).")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors to use for Procrustes alignment (default: 400).")
    parser.add_argument("-o", "--output_dir", type=str, default="../results/gene_split", help="Directory to save results (default: ../results).")
    return parser.parse_args()

def scalar_k(X, Y, R):
    A = np.array(X) @ R
    return np.sum(A * np.array(Y)) / np.sum(A * A)

def main():
    args = get_args()
    dims = args.dims 
    tcgaTypes = common.load_tcga_types()

    mapping = {}
    for seed in args.seeds:
        name = f"gene_split_{seed}"
        pathbase = [Path(args.models_dir) / f"{name}.set{s}.tsv" for s in ["1", "2"]]
        missing = [p for p in pathbase if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Expected files not found for {name}: {missing}")

        mapping[name] = pathbase

    os.makedirs(BASEDIR / args.output_dir, exist_ok=True)

    transform_dim_results = {dim: {} for dim in dims}
    nodecode_dim_results = {dim: {} for dim in dims}
    set1comp_dim_results = {dim: {} for dim in dims}
    set2comp_dim_results = {dim: {} for dim in dims}
    nodecode_scalar_dim_results = {dim: {} for dim in dims}
    transform_scalar_dim_results = {dim: {} for dim in dims}

    dim_rmsd_results = {dim: {} for dim in dims}
    dim_gene_recon_results = {dim: {} for dim in dims}

    for name, pathbase in mapping.items():
        rand_seed = int(name.replace("gene_split_", ""))
        np.random.seed(rand_seed)

        df1 = common.load_expminmax_df(pathbase[0]).rename(index=lambda x:x[:12])
        df2 = common.load_expminmax_df(pathbase[1]).rename(index=lambda x:x[:12])
        isect = tcgaTypes.index.intersection(df1.index)
        df1 = df1.loc[isect]
        df2 = df2.loc[isect]

        df1Tensor = dataframe_tensor(df1).to(device)
        df2Tensor = dataframe_tensor(df2).to(device)

        tcgaTypes = tcgaTypes[isect]
        tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
        tissues = tissueMap.unique()
        full_pool = df1.index  # aligned with df1Embedded/df2Embedded row order

        # Split each tissue into train/test up front (same call common.py used to run internally), so anchors can be drawn from each fold's training samples.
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

        for dim in dims:
            model1 = factory.load( (pathbase[0].parent / (pathbase[0].stem + f".{dim}.model")), device=device )
            model1._sampling = False # Deterministic. Should be set to False with eval (PR#62)
            model1.eval()
            model2 = factory.load( (pathbase[1].parent / (pathbase[1].stem + f".{dim}.model")), device=device )
            model2._sampling = False
            model2.eval()

            with torch.no_grad():
                df1Embedded = model1.encode( df1Tensor )
                df2Embedded = model2.encode( df2Tensor )

            pc_cols = [f"PC{i}" for i in range(df1Embedded.shape[1])]

            # Per-fold df1 -> df2 rotation, anchors drawn only from that fold's training pool, so a
            # sample's rotation never used it as an anchor when its BA/RMSD is later scored on it.
            df1_rotated_decoded_frames = []
            df1_rotated_decoded_frames_scalar = []
            df1_rotated_frames = []
            df1_rotated_frames_scalar = []

            for fold_i in range(n_splits):
                anchor_samples = np.random.choice(train_pool_by_fold[fold_i], args.anchors, replace=False)
                anchor_pos = full_pool.get_indexer(anchor_samples)

                R_fold, k_fold = procrustes_scale(df1Embedded[anchor_pos].cpu().numpy(), df2Embedded[anchor_pos].cpu().numpy())
                k_fold_scalar = scalar_k(df1Embedded[anchor_pos].cpu().numpy(), df2Embedded[anchor_pos].cpu().numpy(), R_fold) # Calculate the scalar k
                rotated = torch.matmul(df1Embedded, torch.tensor(R_fold, dtype=dtype).to(device)) * torch.tensor(k_fold, dtype=dtype).to(device)
                rotated_scalar = torch.matmul(df1Embedded, torch.tensor(R_fold, dtype=dtype).to(device)) * torch.tensor(k_fold_scalar, dtype=dtype).to(device)

                with torch.no_grad():
                    df1_rotated_decoded_frames.append(pd.DataFrame(model2.decoder(rotated).cpu().numpy(), index=df1.index, columns=df2.columns))
                    df1_rotated_decoded_frames_scalar.append(pd.DataFrame(model2.decoder(rotated_scalar).cpu().numpy(), index = df1.index, columns = df2.columns))

                df1_rotated_frames.append(pd.DataFrame(rotated.cpu().numpy(), index=df1.index, columns=pc_cols))
                df1_rotated_frames_scalar.append(pd.DataFrame(rotated_scalar.cpu().numpy(), index=df1.index, columns=pc_cols))

            # Held-out RMSD inputs: no sample's RMSD is ever computed from a rotation that used it as an anchor.
            df1EmbeddedRotatedDecoded_heldout = pd.concat([df1_rotated_decoded_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotatedDecodedScalar_heldout = pd.concat([df1_rotated_decoded_frames_scalar[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotated_heldout = pd.concat([df1_rotated_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotatedScalar_heldout = pd.concat([df1_rotated_frames_scalar[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]

            with torch.no_grad(): # All Decoding
                df1EmbeddedDecoded = pd.DataFrame(model1.decoder(df1Embedded).cpu().numpy(), index=df1.index, columns=df1.columns)
                df2EmbeddedDecoded = pd.DataFrame(model2.decoder(df2Embedded).cpu().numpy(), index=df2.index, columns=df2.columns)
                df1Embedded = pd.DataFrame(df1Embedded.cpu().numpy(), index=df1.index, columns=pc_cols)
                df2Embedded = pd.DataFrame(df2Embedded.cpu().numpy(), index=df2.index, columns=pc_cols)

            common_kwargs = dict(tissues=tissues, tissueMap=tissueMap, tcgaTypes=tcgaTypes, folds_by_tissue=folds_by_tissue, rand_seed=rand_seed)
            transform_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2, transfer_frames=df1_rotated_decoded_frames, **common_kwargs)
            nodecode_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2Embedded, transfer_frames=df1_rotated_frames, **common_kwargs)
            set1comp_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df1, transfer_frames=[df1EmbeddedDecoded] * n_splits, **common_kwargs) # Check df1 performance to later compare to df2, then see how df1 to df1EmbeddedDecoded compares to df1
            set2comp_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2, transfer_frames=[df2EmbeddedDecoded] * n_splits, **common_kwargs) # As long as df1 and df2 performance is similar, Isolate rotation.
            nodecode_scalar_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2Embedded, transfer_frames=df1_rotated_frames_scalar, **common_kwargs)
            transform_scalar_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2, transfer_frames=df1_rotated_decoded_frames_scalar, **common_kwargs)
            
            del model1, model2 # CLEAR MEM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            ### NOTATION: ################## # This RMSD Notation could be Improved, but its clear....
            # raw: Original Df Space       #
            # emb: Embedded (Latent)       #
            # rot: Procrustes Rotatde      #
            # dec: Decoded (Reconstructed) #
            # own: Own Decoder Used        #
            ################################
    
            rmsd_1raw_1embdec = [common.rmsd(df1.iloc[i].values, df1EmbeddedDecoded.iloc[i].values) for i in range(df1.shape[0])]
            rmsd_2raw_1embrotdec = [common.rmsd(df2.iloc[i].values, df1EmbeddedRotatedDecoded_heldout.iloc[i].values) for i in range(df2.shape[0])] # Standard
            rmsd_2emb_1embrot = [common.rmsd(df2Embedded.iloc[i].values, df1EmbeddedRotated_heldout.iloc[i].values) for i in range(df2.shape[0])] # Nodecode
            rmsd_2embdec_1embrotdec = [common.rmsd(df2EmbeddedDecoded.iloc[i].values, df1EmbeddedRotatedDecoded_heldout.iloc[i].values) for i in range(df2.shape[0])]
            rmsd_2raw_2embdec = [common.rmsd(df2.iloc[i].values, df2EmbeddedDecoded.iloc[i].values) for i in range(df2.shape[0])]
            rmsd_2raw_1_embrotdec_scalar = [common.rmsd(df2.iloc[i].values, df1EmbeddedRotatedDecodedScalar_heldout.iloc[i].values) for i in range(df2.shape[0])] # Scalar Standard
            rmsd_2emb_1embrot_scalar = [common.rmsd(df2Embedded.iloc[i].values, df1EmbeddedRotatedScalar_heldout.iloc[i].values) for i in range(df2.shape[0])] # Scalar NodeCode

            dim_rmsd_results[dim][name] = pd.DataFrame({
                "rmsd_1raw_1embdec": rmsd_1raw_1embdec,
                "rmsd_2raw_1embrotdec": rmsd_2raw_1embrotdec,
                "rmsd_2emb_1embrot": rmsd_2emb_1embrot,
                "rmsd_2embdec_1embrotdec": rmsd_2embdec_1embrotdec,
                "rmsd_2raw_2embdec": rmsd_2raw_2embdec,
                "rmsd_2raw_1_embrotdec_scalar":rmsd_2raw_1_embrotdec_scalar,
                "rmsd_2emb_1embrot_scalar":rmsd_2emb_1embrot_scalar},
                index=df2.index)

            dim_gene_recon_results[dim][name] = (df2 - df1EmbeddedRotatedDecoded_heldout).abs().mean(axis=0)

    all_rmsd_data = []
    for dim in dims:
        for seed_name, rmsd_df in dim_rmsd_results[dim].items():
            rmsd_df_copy = rmsd_df.copy()
            rmsd_df_copy['dim'] = dim 
            rmsd_df_copy['seed'] = seed_name
            rmsd_df_copy['sample'] = rmsd_df_copy.index
            all_rmsd_data.append(rmsd_df_copy)

    final_rmsd_df = pd.concat(all_rmsd_data, ignore_index=True) # RMSD
    final_rmsd_df = final_rmsd_df[['dim', 'seed', 'sample', 'rmsd_1raw_1embdec', 'rmsd_2raw_1embrotdec', 'rmsd_2emb_1embrot', 'rmsd_2embdec_1embrotdec', 'rmsd_2raw_2embdec', 'rmsd_2raw_1_embrotdec_scalar', 'rmsd_2emb_1embrot_scalar']]
    
    for dim in dims: # RMSD
        dim_data = final_rmsd_df[final_rmsd_df['dim'] == dim]
        dim_data.to_csv(BASEDIR / f"{args.output_dir}/tcga_genesplit_rmsd.{dim}.tsv", sep="\t", index=False) 

        mean_diff = pd.DataFrame(dim_gene_recon_results[dim]).mean(axis=1) # Gene Reconstruction
        gene_recon_df = pd.DataFrame(
            [mean_diff, mean_diff - mean_diff.mean()],
            index=["mean_diff", "delta"])
        gene_recon_df.to_csv(BASEDIR / f"{args.output_dir}/tcga_genesplit_gene_reconstruction.{dim}.tsv", sep="\t")

    for dim in dims:
        with open(BASEDIR / f"{args.output_dir}/tcga_genesplit_nodecode.{dim}.json", "wt") as handle:
            json.dump(nodecode_dim_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/tcga_genesplit_nodecode_scalar.{dim}.json", "wt") as handle:
            json.dump(nodecode_scalar_dim_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/tcga_genesplit_set1comp.{dim}.json", "wt") as handle:
            json.dump(set1comp_dim_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/tcga_genesplit_set2comp.{dim}.json", "wt") as handle:
            json.dump(set2comp_dim_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/tcga_genesplit.{dim}.json", "wt") as handle:
            json.dump(transform_dim_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/tcga_genesplit_scalar.{dim}.json", "wt") as handle:
            json.dump(transform_scalar_dim_results[dim], handle)

if __name__ == "__main__":
    main()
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

def lsq_k(X, Y, R):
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

        mapping[str(seed)] = pathbase

    os.makedirs(BASEDIR / args.output_dir, exist_ok=True)

    transform_dim_results = {dim: {} for dim in dims}
    nodecode_dim_results = {dim: {} for dim in dims}
    set2comp_dim_results = {dim: {} for dim in dims}
    nodecode_lsq_dim_results = {dim: {} for dim in dims}
    transform_lsq_dim_results = {dim: {} for dim in dims}

    dim_rmsd_results = {dim: {} for dim in dims}
    dim_gene_recon_results = {dim: {} for dim in dims}

    for snum, (name, pathbase) in enumerate(mapping.items()):
        print(f"Running seed {name} ({snum+1}/{len(mapping)})")
        rand_seed = int(name)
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

        for dnum, dim in enumerate(dims):
            print(f"Running dim {dim} ({dnum+1}/{len(dims)})")
            print("\tEncoding and aligning folds...")
            model1 = factory.load( (Path(args.models_dir) / f"TCGA-SETA-RNA-AE-{dim}-{name}.model"), device=device )
            model1._sampling = False # Deterministic. Should be set to False with eval (PR#62)
            model1.eval()
            model2 = factory.load( (Path(args.models_dir) / f"TCGA-SETB-RNA-AE-{dim}-{name}.model"), device=device )
            model2._sampling = False
            model2.eval()

            with torch.no_grad():
                df1Embedded = model1.encode( df1Tensor )
                df2Embedded = model2.encode( df2Tensor )

            pc_cols = [f"PC{i}" for i in range(df1Embedded.shape[1])]

            # Per-fold df1 -> df2 rotation, anchors drawn only from that fold's training pool, never anchor when BA/RMSD is scored.
            df1_rotated_decoded_frames = []
            df1_rotated_decoded_frames_lsq = []
            df1_rotated_frames = []
            df1_rotated_frames_lsq = []

            for fold_i in range(n_splits):
                anchor_samples = np.random.choice(train_pool_by_fold[fold_i], args.anchors, replace=False)
                anchor_pos = full_pool.get_indexer(anchor_samples)

                R_fold, k_fold, x_fold, y_fold, _ = procrustes_scale_centered(df1Embedded[anchor_pos].cpu().numpy(), df2Embedded[anchor_pos].cpu().numpy())
                k_fold_lsq = lsq_k(df1Embedded[anchor_pos].cpu().numpy() - x_fold, df2Embedded[anchor_pos].cpu().numpy() - y_fold, R_fold) # Calculate the least-squares k
                x_fold = torch.tensor(x_fold, dtype=dtype).to(device)
                y_fold = torch.tensor(y_fold, dtype=dtype).to(device)
                rotated = (torch.matmul(df1Embedded - x_fold, torch.tensor(R_fold, dtype=dtype).to(device)) * torch.tensor(k_fold, dtype=dtype).to(device)) + y_fold
                rotated_lsq = (torch.matmul(df1Embedded - x_fold, torch.tensor(R_fold, dtype=dtype).to(device)) * torch.tensor(k_fold_lsq, dtype=dtype).to(device)) + y_fold

                with torch.no_grad():
                    df1_rotated_decoded_frames.append(pd.DataFrame(model2.decoder(rotated).cpu().numpy(), index=df1.index, columns=df2.columns))
                    df1_rotated_decoded_frames_lsq.append(pd.DataFrame(model2.decoder(rotated_lsq).cpu().numpy(), index = df1.index, columns = df2.columns))

                df1_rotated_frames.append(pd.DataFrame(rotated.cpu().numpy(), index=df1.index, columns=pc_cols))
                df1_rotated_frames_lsq.append(pd.DataFrame(rotated_lsq.cpu().numpy(), index=df1.index, columns=pc_cols))

            # Held-out RMSD inputs: no sample's RMSD is ever computed from a rotation that used it as an anchor.
            df1EmbeddedRotatedDecoded_heldout = pd.concat([df1_rotated_decoded_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotatedDecodedLsq_heldout = pd.concat([df1_rotated_decoded_frames_lsq[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotated_heldout = pd.concat([df1_rotated_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]
            df1EmbeddedRotatedLsq_heldout = pd.concat([df1_rotated_frames_lsq[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[df1.index]

            with torch.no_grad(): # All Decoding
                df1EmbeddedDecoded = pd.DataFrame(model1.decoder(df1Embedded).cpu().numpy(), index=df1.index, columns=df1.columns)
                df2EmbeddedDecoded = pd.DataFrame(model2.decoder(df2Embedded).cpu().numpy(), index=df2.index, columns=df2.columns)
                df1Embedded = pd.DataFrame(df1Embedded.cpu().numpy(), index=df1.index, columns=pc_cols)
                df2Embedded = pd.DataFrame(df2Embedded.cpu().numpy(), index=df2.index, columns=pc_cols)

            print("\tTraining classifiers...")
            common_kwargs = dict(tissues=tissues, tissueMap=tissueMap, tcgaTypes=tcgaTypes, folds_by_tissue=folds_by_tissue, rand_seed=rand_seed)
            transform_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2, transfer_frames=df1_rotated_decoded_frames, **common_kwargs)
            nodecode_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2Embedded, transfer_frames=df1_rotated_frames, **common_kwargs)
            set2comp_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2, transfer_frames=[df2EmbeddedDecoded] * n_splits, **common_kwargs)
            nodecode_lsq_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2Embedded, transfer_frames=df1_rotated_frames_lsq, **common_kwargs)
            transform_lsq_dim_results[dim][name] = common.train_rfs_calc_ba(training_df=df2, transfer_frames=df1_rotated_decoded_frames_lsq, **common_kwargs)
            
            del model1, model2 # CLEAR MEM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            ### NOTATION: ################## # This RMSD Notation could be Improved, but its clear....
            # raw: Original Df Space       #
            # emb: Embedded (Latent)       #
            # rot: Procrustes Rotatde      #
            # dec: Decoded (Reconstructed) #
            ################################

            print("\tComputing RMSD...")
            rmsd_1raw_1embdec = [common.rmsd(df1.iloc[i].values, df1EmbeddedDecoded.iloc[i].values) for i in range(df1.shape[0])]
            rmsd_2raw_1embrotdec = [common.rmsd(df2.iloc[i].values, df1EmbeddedRotatedDecoded_heldout.iloc[i].values) for i in range(df2.shape[0])] # Standard
            rmsd_2emb_1embrot = [common.rmsd(df2Embedded.iloc[i].values, df1EmbeddedRotated_heldout.iloc[i].values) for i in range(df2.shape[0])] # Nodecode
            rmsd_2embdec_1embrotdec = [common.rmsd(df2EmbeddedDecoded.iloc[i].values, df1EmbeddedRotatedDecoded_heldout.iloc[i].values) for i in range(df2.shape[0])]
            rmsd_2raw_2embdec = [common.rmsd(df2.iloc[i].values, df2EmbeddedDecoded.iloc[i].values) for i in range(df2.shape[0])]
            rmsd_2raw_1embrotdec_lsq = [common.rmsd(df2.iloc[i].values, df1EmbeddedRotatedDecodedLsq_heldout.iloc[i].values) for i in range(df2.shape[0])] # Least-squares k Standard
            rmsd_2emb_1embrot_lsq = [common.rmsd(df2Embedded.iloc[i].values, df1EmbeddedRotatedLsq_heldout.iloc[i].values) for i in range(df2.shape[0])] # Least-squares k NodeCode

            dim_rmsd_results[dim][name] = pd.DataFrame({
                "recon_rmsd_source": rmsd_1raw_1embdec,
                "transform_rmsd": rmsd_2raw_1embrotdec,
                "alignment_rmsd": rmsd_2emb_1embrot,
                "decoded_alignment_rmsd": rmsd_2embdec_1embrotdec,
                "recon_rmsd_target": rmsd_2raw_2embdec,
                "transform_rmsd_lsq": rmsd_2raw_1embrotdec_lsq,
                "alignment_rmsd_lsq": rmsd_2emb_1embrot_lsq},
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

    final_rmsd_df = pd.concat(all_rmsd_data, ignore_index=True)
    final_rmsd_df = final_rmsd_df[['dim', 'seed', 'sample', 'recon_rmsd_source', 'transform_rmsd', 'alignment_rmsd', 'decoded_alignment_rmsd', 'recon_rmsd_target', 'transform_rmsd_lsq', 'alignment_rmsd_lsq']]
    
    for dim in dims: # RMSD
        dim_data = final_rmsd_df[final_rmsd_df['dim'] == dim]
        rmsd_path = BASEDIR / f"{args.output_dir}/tcga_genesplit_rmsd.{dim}.tsv"
        dim_data.to_csv(rmsd_path, sep="\t", index=False)
        print(f"Saved {rmsd_path}")

        mean_diff = pd.DataFrame(dim_gene_recon_results[dim]).mean(axis=1)
        gene_recon_df = pd.DataFrame({"mean_diff": mean_diff, "delta": mean_diff - mean_diff.mean()})
        gene_recon_df.index.name = "gene"
        gene_recon_path = BASEDIR / f"{args.output_dir}/tcga_genesplit_gene_reconstruction.{dim}.tsv"
        gene_recon_df.to_csv(gene_recon_path, sep="\t")
        print(f"Saved {gene_recon_path}")

    for dim in dims:
        json_outputs = { # "nodecode" = embedding-space transform, figures/stats label it "embedding"
            "tcga_genesplit_nodecode": nodecode_dim_results,
            "tcga_genesplit_nodecode_lsq": nodecode_lsq_dim_results,
            "tcga_genesplit_set2comp": set2comp_dim_results,
            "tcga_genesplit": transform_dim_results,
            "tcga_genesplit_lsq": transform_lsq_dim_results}
        for json_base, dim_results in json_outputs.items():
            json_path = BASEDIR / f"{args.output_dir}/{json_base}.{dim}.json"
            with open(json_path, "wt") as handle:
                json.dump(dim_results[dim], handle)
            print(f"Saved {json_path}")

if __name__ == "__main__":
    main()
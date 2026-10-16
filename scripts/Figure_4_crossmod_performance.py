#!/usr/bin/env python
import gc
import json
import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(".."))
import common
import torch
import argparse
from pathlib import Path
from embkit import dataframe_tensor, tensor_dataframe, get_device
from embkit import factory
import embkit.models.vae
from embkit.align import procrustes_scale_centered
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA

def get_args():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Random seeds for reproducibility of anchor sampling and RF training (default: 42 123 456 789 101112).")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors to use for Procrustes alignment (default: 400).")
    parser.add_argument("-o", "--output_dir", type=str, default="../results/cross_modality/", help="Directory to save results (default: ../results).")
    return parser.parse_args()

def main():
    args = get_args()
    anchors = args.anchors
    dims = args.dims

    meth_rppa_results = {dim: {} for dim in dims}
    rppa_meth_results = {dim: {} for dim in dims}
    meth_rna_results = {dim: {} for dim in dims}
    rna_meth_results = {dim: {} for dim in dims}
    rppa_rna_results = {dim: {} for dim in dims}
    rna_rppa_results = {dim: {} for dim in dims}
    meth_rppa_direct_results = {dim: {} for dim in dims}
    rppa_meth_direct_results = {dim: {} for dim in dims}
    rmsd_results = {dim: {} for dim in dims}
    rotation_results = {dim: {} for dim in dims}
    singular_value_results = {dim: [] for dim in dims}
    pca_variance_results = {dim: [] for dim in dims}
    meth_rppa_results_embedded = {dim: {} for dim in dims} # Embedded-space (no decode) counterparts
    rppa_meth_results_embedded = {dim: {} for dim in dims}
    meth_rppa_direct_results_embedded = {dim: {} for dim in dims}
    rppa_meth_direct_results_embedded = {dim: {} for dim in dims}


    BASEDIR = Path(__file__).parent
    os.makedirs(BASEDIR / args.output_dir, exist_ok=True)
    device = get_device()
    dtype=torch.float32
    
    rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap = common.load_tcga_all()
    full_pool = rna.index  # aligned with rna_embedded/meth_embedded/rppa_embedded row order

    for name, d in [("rna", rna), ("meth", meth), ("rppa", rppa)]:
        if len(d) == 0:
            print(f"Expected: {len(common.load_tcga_types())}, Got: {len(rna)}.")
            raise ValueError(f"Loading Failed: {name} has no common entries with other datasets.")

    for dim in dims: # Load in the models, set to eval mode
        rna_model = factory.load(f"{args.models_dir}/tcga.rna_tumor.{dim}.model", device=device, dtype=dtype)
        rna_model.to(device)
        rna_model.eval() # No .encoder.eval()

        meth_model = factory.load(f"{args.models_dir}/tcga.hm450_tumor.{dim}.model", device=device, dtype=dtype)
        meth_model.to(device)
        meth_model.eval()

        rppa_model = factory.load(f"{args.models_dir}/tcga.rppa_tumor.{dim}.model", device=device, dtype=dtype)
        rppa_model.to(device)
        rppa_model.eval()

        with torch.no_grad(): # Encode own data
            rna_embedded = rna_model.encode(dataframe_tensor(rna))
            meth_embedded = meth_model.encode(dataframe_tensor(meth))
            rppa_embedded = rppa_model.encode(dataframe_tensor(rppa))

        meth_embedded_df = tensor_dataframe(meth_embedded, index=meth.index) # Embedded-space classifier training targets
        rppa_embedded_df = tensor_dataframe(rppa_embedded, index=rppa.index)

        for modality, emb in [("rna", rna_embedded), ("meth", meth_embedded), ("rppa", rppa_embedded)]: # Standard PCA per modality's own embedded space
            pca = PCA().fit(emb.cpu().numpy())
            pca_variance_results[dim].append(pd.DataFrame({
                "dim": dim, "modality": modality,
                "component": range(1, len(pca.explained_variance_ratio_) + 1),
                "variance_ratio": pca.explained_variance_ratio_}))

        for rand_seed in args.seeds:
            np.random.seed(rand_seed)
            seed_name = str(rand_seed)
            print(f"  Seed {rand_seed}")

            alignSet = np.random.choice(len(rna_embedded), anchors, replace = False) # Sample intersect. No Spearman, samples are shared. 

            R_meth_rna, k_meth_rna, x_meth_rna, y_meth_rna, _ = procrustes_scale_centered(meth_embedded[alignSet].cpu().numpy(),rna_embedded[alignSet].cpu().numpy()) # Procrustes to get the rot, scaling
            R_rna_meth, k_rna_meth, x_rna_meth, y_rna_meth, _ = procrustes_scale_centered(rna_embedded[alignSet].cpu().numpy(),meth_embedded[alignSet].cpu().numpy())
            R_rppa_rna, k_rppa_rna, x_rppa_rna, y_rppa_rna, _ = procrustes_scale_centered(rppa_embedded[alignSet].cpu().numpy(),rna_embedded[alignSet].cpu().numpy())
            R_rna_rppa, k_rna_rppa, x_rna_rppa, y_rna_rppa, _ = procrustes_scale_centered(rna_embedded[alignSet].cpu().numpy(),rppa_embedded[alignSet].cpu().numpy())
            R_meth_rppa_direct, k_meth_rppa_direct, x_meth_rppa_direct, y_meth_rppa_direct, _ = procrustes_scale_centered(meth_embedded[alignSet].cpu().numpy(), rppa_embedded[alignSet].cpu().numpy())# Direct Transformations (No RNA Intermediate)
            R_rppa_meth_direct, k_rppa_meth_direct, x_rppa_meth_direct, y_rppa_meth_direct, _ = procrustes_scale_centered(rppa_embedded[alignSet].cpu().numpy(), meth_embedded[alignSet].cpu().numpy())

            rotation_results[dim][seed_name] = {
                "meth_rna_R": R_meth_rna, "meth_rna_k": k_meth_rna, "meth_rna_x": x_meth_rna, "meth_rna_y": y_meth_rna,
                "rna_meth_R": R_rna_meth, "rna_meth_k": k_rna_meth, "rna_meth_x": x_rna_meth, "rna_meth_y": y_rna_meth,
                "rppa_rna_R": R_rppa_rna, "rppa_rna_k": k_rppa_rna, "rppa_rna_x": x_rppa_rna, "rppa_rna_y": y_rppa_rna,
                "rna_rppa_R": R_rna_rppa, "rna_rppa_k": k_rna_rppa, "rna_rppa_x": x_rna_rppa, "rna_rppa_y": y_rna_rppa,
                "meth_rppa_direct_R": R_meth_rppa_direct, "meth_rppa_direct_k": k_meth_rppa_direct, "meth_rppa_direct_x": x_meth_rppa_direct, "meth_rppa_direct_y": y_meth_rppa_direct,
                "rppa_meth_direct_R": R_rppa_meth_direct, "rppa_meth_direct_k": k_rppa_meth_direct, "rppa_meth_direct_x": x_rppa_meth_direct, "rppa_meth_direct_y": y_rppa_meth_direct}

            with torch.no_grad(): # Decode
                rna_baseline = pd.DataFrame(rna_model.decoder(rna_embedded).cpu().numpy(), index = rna.index, columns =rna.columns) # Baseline performance stats
                meth_baseline = pd.DataFrame(meth_model.decoder(meth_embedded).cpu().numpy(), index = meth.index, columns = meth.columns)
                rppa_baseline = pd.DataFrame(rppa_model.decoder(rppa_embedded).cpu().numpy(), index = rppa.index, columns = rppa.columns)

            # Split each tissue into train/test up front (same call common.py used to run internally), so anchors can be drawn from each fold's training samples.
            n_splits = 3 # KIRC 3 fold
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

            meth_rna_frames, rna_meth_frames = [], [] # One anchor set per fold, isolating transform differences
            rppa_rna_frames, rna_rppa_frames = [], []
            meth_rppa_direct_frames, rppa_meth_direct_frames = [], []
            meth_rppa_frames, rppa_meth_frames = [], []

            meth_rppa_direct_frames_embedded, rppa_meth_direct_frames_embedded = [], [] # Embedded-space (pre-decode) counterparts
            meth_rppa_frames_embedded, rppa_meth_frames_embedded = [], []

            for fold_i in range(n_splits):
                anchor_samples = np.random.choice(train_pool_by_fold[fold_i], anchors, replace=False)
                pos = full_pool.get_indexer(anchor_samples)

                R_meth_rna_f, k_meth_rna_f, x_meth_rna_f, y_meth_rna_f, S_meth_rna_f = procrustes_scale_centered(meth_embedded[pos].cpu().numpy(), rna_embedded[pos].cpu().numpy())
                R_rna_meth_f, k_rna_meth_f, x_rna_meth_f, y_rna_meth_f, S_rna_meth_f = procrustes_scale_centered(rna_embedded[pos].cpu().numpy(), meth_embedded[pos].cpu().numpy())
                R_rppa_rna_f, k_rppa_rna_f, x_rppa_rna_f, y_rppa_rna_f, S_rppa_rna_f = procrustes_scale_centered(rppa_embedded[pos].cpu().numpy(), rna_embedded[pos].cpu().numpy())
                R_rna_rppa_f, k_rna_rppa_f, x_rna_rppa_f, y_rna_rppa_f, S_rna_rppa_f = procrustes_scale_centered(rna_embedded[pos].cpu().numpy(), rppa_embedded[pos].cpu().numpy())
                R_meth_rppa_direct_f, k_meth_rppa_direct_f, x_meth_rppa_direct_f, y_meth_rppa_direct_f, S_meth_rppa_direct_f = procrustes_scale_centered(meth_embedded[pos].cpu().numpy(), rppa_embedded[pos].cpu().numpy())
                R_rppa_meth_direct_f, k_rppa_meth_direct_f, x_rppa_meth_direct_f, y_rppa_meth_direct_f, S_rppa_meth_direct_f = procrustes_scale_centered(rppa_embedded[pos].cpu().numpy(), meth_embedded[pos].cpu().numpy())

                for pair, S in [
                        ("meth_rna", S_meth_rna_f), ("rna_meth", S_rna_meth_f),
                        ("rppa_rna", S_rppa_rna_f), ("rna_rppa", S_rna_rppa_f),
                        ("meth_rppa_direct", S_meth_rppa_direct_f), ("rppa_meth_direct", S_rppa_meth_direct_f)]:
                    singular_value_results[dim].append(pd.DataFrame({
                        "dim": dim, "pair": pair, "seed": seed_name, "fold": fold_i,
                        "component": range(1, len(S) + 1), "singular_value": S}))

                x_meth_rna_f = torch.tensor(x_meth_rna_f, dtype=dtype).to(device)
                y_meth_rna_f = torch.tensor(y_meth_rna_f, dtype=dtype).to(device)
                x_rna_meth_f = torch.tensor(x_rna_meth_f, dtype=dtype).to(device)
                y_rna_meth_f = torch.tensor(y_rna_meth_f, dtype=dtype).to(device)
                x_rppa_rna_f = torch.tensor(x_rppa_rna_f, dtype=dtype).to(device)
                y_rppa_rna_f = torch.tensor(y_rppa_rna_f, dtype=dtype).to(device)
                x_rna_rppa_f = torch.tensor(x_rna_rppa_f, dtype=dtype).to(device)
                y_rna_rppa_f = torch.tensor(y_rna_rppa_f, dtype=dtype).to(device)
                x_meth_rppa_direct_f = torch.tensor(x_meth_rppa_direct_f, dtype=dtype).to(device)
                y_meth_rppa_direct_f = torch.tensor(y_meth_rppa_direct_f, dtype=dtype).to(device)
                x_rppa_meth_direct_f = torch.tensor(x_rppa_meth_direct_f, dtype=dtype).to(device)
                y_rppa_meth_direct_f = torch.tensor(y_rppa_meth_direct_f, dtype=dtype).to(device)

                meth_rna_rot_f = (torch.matmul(meth_embedded - x_meth_rna_f, torch.tensor(R_meth_rna_f, dtype=dtype).to(device)) * torch.tensor(k_meth_rna_f, dtype=dtype).to(device)) + y_meth_rna_f
                rna_meth_rot_f = (torch.matmul(rna_embedded - x_rna_meth_f, torch.tensor(R_rna_meth_f, dtype=dtype).to(device)) * torch.tensor(k_rna_meth_f, dtype=dtype).to(device)) + y_rna_meth_f
                rppa_rna_rot_f = (torch.matmul(rppa_embedded - x_rppa_rna_f, torch.tensor(R_rppa_rna_f, dtype=dtype).to(device)) * torch.tensor(k_rppa_rna_f, dtype=dtype).to(device)) + y_rppa_rna_f
                rna_rppa_rot_f = (torch.matmul(rna_embedded - x_rna_rppa_f, torch.tensor(R_rna_rppa_f, dtype=dtype).to(device)) * torch.tensor(k_rna_rppa_f, dtype=dtype).to(device)) + y_rna_rppa_f
                #This is not problematic 2-hop. Hop fit on source data. Depreciate?
                meth_rppa_rot_f = (torch.matmul(meth_rna_rot_f - x_rna_rppa_f, torch.tensor(R_rna_rppa_f, dtype=dtype).to(device)) * torch.tensor(k_rna_rppa_f, dtype=dtype).to(device)) + y_rna_rppa_f # RNA Intermediate
                rppa_meth_rot_f = (torch.matmul(rppa_rna_rot_f - x_rna_meth_f, torch.tensor(R_rna_meth_f, dtype=dtype).to(device)) * torch.tensor(k_rna_meth_f, dtype=dtype).to(device)) + y_rna_meth_f
                rppa_meth_rot_direct_f = (torch.matmul(rppa_embedded - x_rppa_meth_direct_f, torch.tensor(R_rppa_meth_direct_f, dtype=dtype).to(device)) * torch.tensor(k_rppa_meth_direct_f, dtype=dtype).to(device)) + y_rppa_meth_direct_f
                meth_rppa_rot_direct_f = (torch.matmul(meth_embedded - x_meth_rppa_direct_f, torch.tensor(R_meth_rppa_direct_f, dtype=dtype).to(device)) * torch.tensor(k_meth_rppa_direct_f, dtype=dtype).to(device)) + y_meth_rppa_direct_f

                meth_rppa_frames_embedded.append(tensor_dataframe(meth_rppa_rot_f, index=meth.index)) # Embedded-space (pre-decode) counterparts
                rppa_meth_frames_embedded.append(tensor_dataframe(rppa_meth_rot_f, index=rppa.index))
                rppa_meth_direct_frames_embedded.append(tensor_dataframe(rppa_meth_rot_direct_f, index=rppa.index))
                meth_rppa_direct_frames_embedded.append(tensor_dataframe(meth_rppa_rot_direct_f, index=meth.index))

                with torch.no_grad():
                    meth_rna_frames.append(pd.DataFrame(rna_model.decoder(meth_rna_rot_f).cpu().numpy(), index=meth.index, columns=rna.columns))
                    rna_meth_frames.append(pd.DataFrame(meth_model.decoder(rna_meth_rot_f).cpu().numpy(), index=rna.index, columns=meth.columns))
                    rppa_rna_frames.append(pd.DataFrame(rna_model.decoder(rppa_rna_rot_f).cpu().numpy(), index=rppa.index, columns=rna.columns))
                    rna_rppa_frames.append(pd.DataFrame(rppa_model.decoder(rna_rppa_rot_f).cpu().numpy(), index=rna.index, columns=rppa.columns))
                    meth_rppa_frames.append(pd.DataFrame(rppa_model.decoder(meth_rppa_rot_f).cpu().numpy(), index=meth.index, columns=rppa.columns))
                    rppa_meth_frames.append(pd.DataFrame(meth_model.decoder(rppa_meth_rot_f).cpu().numpy(), index=rppa.index, columns=meth.columns))
                    meth_rppa_direct_frames.append(pd.DataFrame(rppa_model.decoder(meth_rppa_rot_direct_f).cpu().numpy(), index=meth.index, columns=rppa.columns))
                    rppa_meth_direct_frames.append(pd.DataFrame(meth_model.decoder(rppa_meth_rot_direct_f).cpu().numpy(), index=rppa.index, columns=meth.columns))

            # Held-out RMSD inputs: no sample's RMSD is ever computed from a rotation that used it as an anchor.
            meth_rna_transform = pd.concat([meth_rna_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[meth.index]
            rna_meth_transform = pd.concat([rna_meth_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[rna.index]
            rppa_rna_transform = pd.concat([rppa_rna_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[rppa.index]
            rna_rppa_transform = pd.concat([rna_rppa_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[rna.index]
            meth_rppa_transform = pd.concat([meth_rppa_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[meth.index]
            rppa_meth_transform = pd.concat([rppa_meth_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[rppa.index]
            meth_rppa_transform_direct = pd.concat([meth_rppa_direct_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[meth.index]
            rppa_meth_transform_direct = pd.concat([rppa_meth_direct_frames[fold_i].loc[test_pool_by_fold[fold_i]] for fold_i in range(n_splits)]).loc[rppa.index]

            common_kwargs = dict(tissues=tissues, tissueMap=tissueMap, tcgaTypes=tcgaTypes, folds_by_tissue=folds_by_tissue, rand_seed=rand_seed)
            meth_rppa_direct_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=rppa, transfer_frames=meth_rppa_direct_frames, **common_kwargs)
            rppa_meth_direct_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=meth, transfer_frames=rppa_meth_direct_frames, **common_kwargs)
            meth_rppa_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=rppa, transfer_frames=meth_rppa_frames, **common_kwargs)
            rppa_meth_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=meth, transfer_frames=rppa_meth_frames, **common_kwargs)

            meth_rna_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=rna, transfer_frames=meth_rna_frames, **common_kwargs)
            rna_meth_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=meth, transfer_frames=rna_meth_frames, **common_kwargs)
            rppa_rna_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=rna, transfer_frames=rppa_rna_frames, **common_kwargs)
            rna_rppa_results[dim][seed_name] = common.train_rfs_calc_ba(training_df=rppa, transfer_frames=rna_rppa_frames, **common_kwargs)

            meth_rppa_direct_results_embedded[dim][seed_name] = common.train_rfs_calc_ba(training_df=rppa_embedded_df, transfer_frames=meth_rppa_direct_frames_embedded, **common_kwargs)
            rppa_meth_direct_results_embedded[dim][seed_name] = common.train_rfs_calc_ba(training_df=meth_embedded_df, transfer_frames=rppa_meth_direct_frames_embedded, **common_kwargs)
            meth_rppa_results_embedded[dim][seed_name] = common.train_rfs_calc_ba(training_df=rppa_embedded_df, transfer_frames=meth_rppa_frames_embedded, **common_kwargs)
            rppa_meth_results_embedded[dim][seed_name] = common.train_rfs_calc_ba(training_df=meth_embedded_df, transfer_frames=rppa_meth_frames_embedded, **common_kwargs)

            rmsd_rnafromrppa = [common.rmsd(rna.iloc[i].values, rppa_rna_transform.iloc[i].values) for i in range(rna.shape[0])]
            rmsd_rnafrommeth = [common.rmsd(rna.iloc[i].values, meth_rna_transform.iloc[i].values) for i in range(rna.shape[0])]
            rmsd_methfromrna = [common.rmsd(meth.iloc[i].values, rna_meth_transform.iloc[i].values) for i in range(meth.shape[0])]
            rmsd_rppafromrna = [common.rmsd(rppa.iloc[i].values, rna_rppa_transform.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_rppafrommeth_direct = [common.rmsd(rppa.iloc[i].values, meth_rppa_transform_direct.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_methfromrppa_direct = [common.rmsd(meth.iloc[i].values, rppa_meth_transform_direct.iloc[i].values) for i in range(meth.shape[0])]
            rmsd_rppafrommeth = [common.rmsd(rppa.iloc[i].values, meth_rppa_transform.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_methfromrppa = [common.rmsd(meth.iloc[i].values, rppa_meth_transform.iloc[i].values) for i in range(meth.shape[0])]
            rmsd_rna_baseline = [common.rmsd(rna.iloc[i].values, rna_baseline.iloc[i].values) for i in range(rna.shape[0])]
            rmsd_rppa_baseline = [common.rmsd(rppa.iloc[i].values, rppa_baseline.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_meth_baseline = [common.rmsd(meth.iloc[i].values, meth_baseline.iloc[i].values) for i in range(meth.shape[0])]

            rmsd_results[dim][seed_name] = pd.DataFrame({
                "rmsd_rna_from_rppa": rmsd_rnafromrppa,
                "rmsd_rna_from_meth": rmsd_rnafrommeth,
                "rmsd_meth_from_rna": rmsd_methfromrna,
                "rmsd_rppa_from_rna": rmsd_rppafromrna,
                "rmsd_rppa_from_meth":rmsd_rppafrommeth,
                "rmsd_meth_from_rppa":rmsd_methfromrppa,
                "rmsd_rna_baseline": rmsd_rna_baseline,
                "rmsd_rppa_baseline": rmsd_rppa_baseline,
                "rmsd_meth_baseline": rmsd_meth_baseline,
                "rmsd_rppa_from_meth_direct":rmsd_rppafrommeth_direct,
                "rmsd_meth_from_rppa_direct":rmsd_methfromrppa_direct},
                index=rna.index)

            del meth_rna_transform, rna_meth_transform, rppa_rna_transform, rppa_meth_transform_direct, meth_rppa_transform_direct, rna_rppa_transform, meth_rppa_transform, rppa_meth_transform
            del rna_baseline, meth_baseline, rppa_baseline
            gc.collect()

        del rppa_model, rna_model, meth_model, rna_embedded, meth_embedded, rppa_embedded, meth_embedded_df, rppa_embedded_df
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dim_rmsd_data = []
        for seed_name, rmsd_df in rmsd_results[dim].items():
            rmsd_copy = rmsd_df.copy()
            rmsd_copy["dim"] = dim
            rmsd_copy["seed"] = seed_name
            rmsd_copy["sample"] = rmsd_copy.index
            dim_rmsd_data.append(rmsd_copy)

        dim_rmsd_data = pd.concat(dim_rmsd_data, ignore_index=True)
        dim_rmsd_data = dim_rmsd_data[['dim', 'seed', 'sample', 'rmsd_rna_from_rppa', 'rmsd_rna_from_meth', 'rmsd_meth_from_rna', 'rmsd_rppa_from_rna', 'rmsd_rppa_from_meth', 'rmsd_meth_from_rppa', 'rmsd_rna_baseline', 'rmsd_rppa_baseline', 'rmsd_meth_baseline', 'rmsd_rppa_from_meth_direct', 'rmsd_meth_from_rppa_direct']]
        dim_rmsd_data.to_csv(BASEDIR / f"{args.output_dir}/tcga_genesplit_rmsd.{dim}.tsv", sep="\t", index=False)

        # Full Transforms
        with open(BASEDIR / f"{args.output_dir}/meth_to_rppa.{dim}.json", "wt") as handle:
            json.dump(meth_rppa_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa_to_meth.{dim}.json", "wt") as handle:
            json.dump(rppa_meth_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/meth_to_rna.{dim}.json", "wt") as handle:
            json.dump(meth_rna_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rna_to_meth.{dim}.json", "wt") as handle:
            json.dump(rna_meth_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa_to_rna.{dim}.json", "wt") as handle:
            json.dump(rppa_rna_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rna_to_rppa.{dim}.json", "wt") as handle:
            json.dump(rna_rppa_results[dim], handle)

        with open(BASEDIR / f"{args.output_dir}/meth_to_rppa_direct.{dim}.json", "wt") as handle:
            json.dump(meth_rppa_direct_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa_to_meth_direct.{dim}.json", "wt") as handle:
            json.dump(rppa_meth_direct_results[dim], handle)
        # Embedded
        with open(BASEDIR / f"{args.output_dir}/meth_to_rppa_embedded.{dim}.json", "wt") as handle:
            json.dump(meth_rppa_results_embedded[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa_to_meth_embedded.{dim}.json", "wt") as handle:
            json.dump(rppa_meth_results_embedded[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/meth_to_rppa_direct_embedded.{dim}.json", "wt") as handle:
            json.dump(meth_rppa_direct_results_embedded[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa_to_meth_direct_embedded.{dim}.json", "wt") as handle:
            json.dump(rppa_meth_direct_results_embedded[dim], handle)

        flat = {} # Rotations and scalings (per seed) for the 4 full transforms
        for seed_name, transforms in rotation_results[dim].items():
            for name, arr in transforms.items():
                flat[f"{seed_name}_{name}"] = arr
        np.savez(BASEDIR / f"{args.output_dir}/rotations.{dim}.npz", **flat) #npz save?

        singular_values = pd.concat(singular_value_results[dim], ignore_index=True)
        pca_variances = pd.concat(pca_variance_results[dim], ignore_index=True)
        singular_values.to_csv(BASEDIR / f"{args.output_dir}/singular_values.{dim}.tsv", sep="\t", index=False)
        pca_variances.to_csv(BASEDIR / f"{args.output_dir}/pca_variance.{dim}.tsv", sep="\t", index=False)

if __name__ == "__main__":
     main()


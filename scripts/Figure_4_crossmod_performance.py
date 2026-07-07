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
from embkit import dataframe_tensor, get_device
from embkit import factory
import embkit.models.vae
from embkit.align import procrustes_scale
from sklearn.model_selection import StratifiedKFold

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

    meth_rna_results = {dim: {} for dim in dims}
    rna_meth_results = {dim: {} for dim in dims}
    rppa_rna_results = {dim: {} for dim in dims}
    rna_rppa_results = {dim: {} for dim in dims}
    meth_rppa_results = {dim: {} for dim in dims}
    rppa_meth_results = {dim: {} for dim in dims}
    meth_rppa_direct_results = {dim: {} for dim in dims}
    rppa_meth_direct_results = {dim: {} for dim in dims}
    rmsd_results = {dim: {} for dim in dims}
    rotation_results = {dim: {} for dim in dims}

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

        for rand_seed in args.seeds:
            np.random.seed(rand_seed)
            seed_name = str(rand_seed)
            print(f"  Seed {rand_seed}")

            alignSet = np.random.choice(len(rna_embedded), anchors, replace = False) # Sample intersect. No Spearman, samples are shared. 

            R_meth_rna, k_meth_rna = procrustes_scale(meth_embedded[alignSet].cpu().numpy(),rna_embedded[alignSet].cpu().numpy()) # Procrustes to get the rot, scaling
            R_rna_meth, k_rna_meth = procrustes_scale(rna_embedded[alignSet].cpu().numpy(),meth_embedded[alignSet].cpu().numpy())
            R_rppa_rna, k_rppa_rna = procrustes_scale(rppa_embedded[alignSet].cpu().numpy(),rna_embedded[alignSet].cpu().numpy())
            R_rna_rppa, k_rna_rppa = procrustes_scale(rna_embedded[alignSet].cpu().numpy(),rppa_embedded[alignSet].cpu().numpy())
            R_meth_rppa_direct, k_meth_rppa_direct = procrustes_scale(meth_embedded[alignSet].cpu().numpy(), rppa_embedded[alignSet].cpu().numpy())# Direct Transformations (No RNA Intermediate)
            R_rppa_meth_direct, k_rppa_meth_direct = procrustes_scale(rppa_embedded[alignSet].cpu().numpy(), meth_embedded[alignSet].cpu().numpy())

            rotation_results[dim][seed_name] = {
                "meth_rna_R": R_meth_rna, "meth_rna_k": k_meth_rna,
                "rna_meth_R": R_rna_meth, "rna_meth_k": k_rna_meth,
                "rppa_rna_R": R_rppa_rna, "rppa_rna_k": k_rppa_rna,
                "rna_rppa_R": R_rna_rppa, "rna_rppa_k": k_rna_rppa,
                "meth_rppa_direct_R": R_meth_rppa_direct, "meth_rppa_direct_k": k_meth_rppa_direct,
                "rppa_meth_direct_R": R_rppa_meth_direct, "rppa_meth_direct_k": k_rppa_meth_direct}

            meth_rna_rot = torch.matmul(meth_embedded, torch.tensor(R_meth_rna, dtype = dtype).to(device)) * torch.tensor(k_meth_rna, dtype=dtype).to(device) # Rotate
            rna_meth_rot = torch.matmul(rna_embedded, torch.tensor(R_rna_meth, dtype = dtype).to(device)) * torch.tensor(k_rna_meth, dtype=dtype).to(device)
            rppa_rna_rot = torch.matmul(rppa_embedded, torch.tensor(R_rppa_rna, dtype = dtype).to(device)) * torch.tensor(k_rppa_rna, dtype=dtype).to(device)
            rna_rppa_rot = torch.matmul(rna_embedded, torch.tensor(R_rna_rppa, dtype = dtype).to(device)) * torch.tensor(k_rna_rppa, dtype=dtype).to(device)
            meth_rppa_rot = torch.matmul(meth_rna_rot, torch.tensor(R_rna_rppa, dtype=dtype).to(device)) * torch.tensor(k_rna_rppa, dtype=dtype).to(device) # RNA Intermediate
            rppa_meth_rot = torch.matmul(rppa_rna_rot, torch.tensor(R_rna_meth, dtype=dtype).to(device)) * torch.tensor(k_rna_meth, dtype=dtype).to(device)
            rppa_meth_rot_direct = torch.matmul(rppa_embedded, torch.tensor(R_rppa_meth_direct, dtype = dtype).to(device)) * torch.tensor(k_rppa_meth_direct, dtype=dtype).to(device) # Direct
            meth_rppa_rot_direct = torch.matmul(meth_embedded, torch.tensor(R_meth_rppa_direct, dtype = dtype).to(device)) * torch.tensor(k_meth_rppa_direct, dtype=dtype).to(device)

            with torch.no_grad(): # Decode
                meth_rna_transfer = pd.DataFrame(rna_model.decoder(meth_rna_rot).cpu().numpy(), index=meth.index, columns=rna.columns)
                rna_meth_transfer = pd.DataFrame(meth_model.decoder(rna_meth_rot).cpu().numpy(), index = rna.index, columns=meth.columns)
                rppa_rna_transfer = pd.DataFrame(rna_model.decoder(rppa_rna_rot).cpu().numpy(), index=rppa.index, columns=rna.columns)
                rna_rppa_transfer = pd.DataFrame(rppa_model.decoder(rna_rppa_rot).cpu().numpy(), index=rna.index, columns=rppa.columns)
                meth_rppa_transfer = pd.DataFrame(rppa_model.decoder(meth_rppa_rot).cpu().numpy(), index=meth.index, columns=rppa.columns) # METH -> RNA latent -> RPPA
                rppa_meth_transfer = pd.DataFrame(meth_model.decoder(rppa_meth_rot).cpu().numpy(), index=rppa.index, columns=meth.columns) # RPPA -> RNA latent -> METH
                meth_rppa_transfer_direct = pd.DataFrame(rppa_model.decoder(meth_rppa_rot_direct).cpu().numpy(), index=meth.index, columns = rppa.columns) # METH -> RPPA (DIRECT)
                rppa_meth_transfer_direct = pd.DataFrame(meth_model.decoder(rppa_meth_rot_direct).cpu().numpy(), index=rppa.index, columns = meth.columns) # RPPA -> METH 
                rna_baseline = pd.DataFrame(rna_model.decoder(rna_embedded).cpu().numpy(), index = rna.index, columns =rna.columns) # Baseline performance stats
                meth_baseline = pd.DataFrame(meth_model.decoder(meth_embedded).cpu().numpy(), index = meth.index, columns = meth.columns)
                rppa_baseline = pd.DataFrame(rppa_model.decoder(rppa_embedded).cpu().numpy(), index = rppa.index, columns = rppa.columns)

            # Split each tissue into train/test up front (same call common.py used to run internally), so anchors can be drawn from each fold's training samples.
            n_splits = 3 # KIRC 3 fold
            folds_by_tissue = {}
            train_pool_by_fold = [pd.Index([]) for _ in range(n_splits)]
            for t in tissues:
                curSet = tissueMap[tissueMap == t].index
                kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rand_seed)
                tissue_folds = list(kf.split(curSet, tcgaTypes[curSet]))
                folds_by_tissue[t] = tissue_folds
                for fold_i, (train, test) in enumerate(tissue_folds):
                    train_pool_by_fold[fold_i] = train_pool_by_fold[fold_i].union(curSet[train])

            meth_rna_frames, rna_meth_frames = [], [] # One anchor set per fold, isolating transform differences
            rppa_rna_frames, rna_rppa_frames = [], []
            meth_rppa_direct_frames, rppa_meth_direct_frames = [], []
            meth_rppa_frames, rppa_meth_frames = [], []

            for fold_i in range(n_splits):
                anchor_samples = np.random.choice(train_pool_by_fold[fold_i], anchors, replace=False)
                pos = full_pool.get_indexer(anchor_samples)

                R_meth_rna_f, k_meth_rna_f = procrustes_scale(meth_embedded[pos].cpu().numpy(), rna_embedded[pos].cpu().numpy())
                R_rna_meth_f, k_rna_meth_f = procrustes_scale(rna_embedded[pos].cpu().numpy(), meth_embedded[pos].cpu().numpy())
                R_rppa_rna_f, k_rppa_rna_f = procrustes_scale(rppa_embedded[pos].cpu().numpy(), rna_embedded[pos].cpu().numpy())
                R_rna_rppa_f, k_rna_rppa_f = procrustes_scale(rna_embedded[pos].cpu().numpy(), rppa_embedded[pos].cpu().numpy())
                R_meth_rppa_direct_f, k_meth_rppa_direct_f = procrustes_scale(meth_embedded[pos].cpu().numpy(), rppa_embedded[pos].cpu().numpy())
                R_rppa_meth_direct_f, k_rppa_meth_direct_f = procrustes_scale(rppa_embedded[pos].cpu().numpy(), meth_embedded[pos].cpu().numpy())

                meth_rna_rot_f = torch.matmul(meth_embedded, torch.tensor(R_meth_rna_f, dtype=dtype).to(device)) * torch.tensor(k_meth_rna_f, dtype=dtype).to(device)
                rna_meth_rot_f = torch.matmul(rna_embedded, torch.tensor(R_rna_meth_f, dtype=dtype).to(device)) * torch.tensor(k_rna_meth_f, dtype=dtype).to(device)
                rppa_rna_rot_f = torch.matmul(rppa_embedded, torch.tensor(R_rppa_rna_f, dtype=dtype).to(device)) * torch.tensor(k_rppa_rna_f, dtype=dtype).to(device)
                rna_rppa_rot_f = torch.matmul(rna_embedded, torch.tensor(R_rna_rppa_f, dtype=dtype).to(device)) * torch.tensor(k_rna_rppa_f, dtype=dtype).to(device)
                meth_rppa_rot_f = torch.matmul(meth_rna_rot_f, torch.tensor(R_rna_rppa_f, dtype=dtype).to(device)) * torch.tensor(k_rna_rppa_f, dtype=dtype).to(device) # RNA Intermediate
                rppa_meth_rot_f = torch.matmul(rppa_rna_rot_f, torch.tensor(R_rna_meth_f, dtype=dtype).to(device)) * torch.tensor(k_rna_meth_f, dtype=dtype).to(device)
                rppa_meth_rot_direct_f = torch.matmul(rppa_embedded, torch.tensor(R_rppa_meth_direct_f, dtype=dtype).to(device)) * torch.tensor(k_rppa_meth_direct_f, dtype=dtype).to(device)
                meth_rppa_rot_direct_f = torch.matmul(meth_embedded, torch.tensor(R_meth_rppa_direct_f, dtype=dtype).to(device)) * torch.tensor(k_meth_rppa_direct_f, dtype=dtype).to(device)

                with torch.no_grad():
                    meth_rna_frames.append(pd.DataFrame(rna_model.decoder(meth_rna_rot_f).cpu().numpy(), index=meth.index, columns=rna.columns))
                    rna_meth_frames.append(pd.DataFrame(meth_model.decoder(rna_meth_rot_f).cpu().numpy(), index=rna.index, columns=meth.columns))
                    rppa_rna_frames.append(pd.DataFrame(rna_model.decoder(rppa_rna_rot_f).cpu().numpy(), index=rppa.index, columns=rna.columns))
                    rna_rppa_frames.append(pd.DataFrame(rppa_model.decoder(rna_rppa_rot_f).cpu().numpy(), index=rna.index, columns=rppa.columns))
                    meth_rppa_frames.append(pd.DataFrame(rppa_model.decoder(meth_rppa_rot_f).cpu().numpy(), index=meth.index, columns=rppa.columns))
                    rppa_meth_frames.append(pd.DataFrame(meth_model.decoder(rppa_meth_rot_f).cpu().numpy(), index=rppa.index, columns=meth.columns))
                    meth_rppa_direct_frames.append(pd.DataFrame(rppa_model.decoder(meth_rppa_rot_direct_f).cpu().numpy(), index=meth.index, columns=rppa.columns))
                    rppa_meth_direct_frames.append(pd.DataFrame(meth_model.decoder(rppa_meth_rot_direct_f).cpu().numpy(), index=rppa.index, columns=meth.columns))

            def train_rfs_calc_ba(results_dict, training_df, transfer_frames):
                '''Trains RFs and calculates Balanced Accuracy for each tissue type.'''
                results = {}

                for t in (tissues):
                    curSet = tissueMap[tissueMap == t].index
                    r = common.sample_train_transfer_common_pc(training_df, tcgaTypes, curSet, folds_by_tissue[t], transfer_frames, rand_seed)
                    results[t] = r
                    
                results_dict[dim][seed_name] = results

            train_rfs_calc_ba(meth_rna_results, training_df = rna, transfer_frames = meth_rna_frames)
            train_rfs_calc_ba(rna_meth_results, training_df = meth, transfer_frames = rna_meth_frames)
            train_rfs_calc_ba(rppa_rna_results, training_df = rna, transfer_frames = rppa_rna_frames)
            train_rfs_calc_ba(rna_rppa_results, training_df = rppa, transfer_frames = rna_rppa_frames)
            train_rfs_calc_ba(meth_rppa_direct_results, training_df = rppa, transfer_frames = meth_rppa_direct_frames)
            train_rfs_calc_ba(rppa_meth_direct_results, training_df = meth, transfer_frames = rppa_meth_direct_frames)
            train_rfs_calc_ba(meth_rppa_results, training_df = rppa, transfer_frames = meth_rppa_frames)
            train_rfs_calc_ba(rppa_meth_results, training_df = meth, transfer_frames = rppa_meth_frames)

            rmsd_rnafromrppa = [common.rmsd(rna.iloc[i].values, rppa_rna_transfer.iloc[i].values) for i in range(rna.shape[0])]
            rmsd_rnafrommeth = [common.rmsd(rna.iloc[i].values, meth_rna_transfer.iloc[i].values) for i in range(rna.shape[0])]
            rmsd_methfromrna = [common.rmsd(meth.iloc[i].values, rna_meth_transfer.iloc[i].values) for i in range(meth.shape[0])]
            rmsd_rppafromrna = [common.rmsd(rppa.iloc[i].values, rna_rppa_transfer.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_rppafrommeth_direct = [common.rmsd(rppa.iloc[i].values, meth_rppa_transfer_direct.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_methfromrppa_direct = [common.rmsd(meth.iloc[i].values, rppa_meth_transfer_direct.iloc[i].values) for i in range(meth.shape[0])]
            rmsd_rppafrommeth = [common.rmsd(rppa.iloc[i].values, meth_rppa_transfer.iloc[i].values) for i in range(rppa.shape[0])]
            rmsd_methfromrppa = [common.rmsd(meth.iloc[i].values, rppa_meth_transfer.iloc[i].values) for i in range(meth.shape[0])]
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

            del meth_rna_rot, rna_meth_rot, rppa_rna_rot, rna_rppa_rot, meth_rppa_rot, rppa_meth_rot, rppa_meth_rot_direct, meth_rppa_rot_direct
            del meth_rna_transfer, rna_meth_transfer, rppa_rna_transfer, rppa_meth_transfer_direct, meth_rppa_transfer_direct, rna_rppa_transfer, meth_rppa_transfer, rppa_meth_transfer
            del rna_baseline, meth_baseline, rppa_baseline
            gc.collect()

        del rppa_model, rna_model, meth_model
        del rna_embedded, meth_embedded, rppa_embedded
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

        with open(BASEDIR / f"{args.output_dir}/meth->rna.{dim}.json", "wt") as handle:
            json.dump(meth_rna_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa->rna.{dim}.json", "wt") as handle:
            json.dump(rppa_rna_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rna->meth.{dim}.json", "wt") as handle:
            json.dump(rna_meth_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rna->rppa.{dim}.json", "wt") as handle:
            json.dump(rna_rppa_results[dim], handle)
        # Full Transforms
        with open(BASEDIR / f"{args.output_dir}/meth->rppa.{dim}.json", "wt") as handle:
            json.dump(meth_rppa_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa->meth.{dim}.json", "wt") as handle:
            json.dump(rppa_meth_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/meth->rppa_direct.{dim}.json", "wt") as handle:
            json.dump(meth_rppa_direct_results[dim], handle)
        with open(BASEDIR / f"{args.output_dir}/rppa->meth_direct.{dim}.json", "wt") as handle:
            json.dump(rppa_meth_direct_results[dim], handle)

        flat = {} # Rotations and scalings (per seed) for the 4 full transforms
        for seed_name, transforms in rotation_results[dim].items():
            for name, arr in transforms.items():
                flat[f"{seed_name}_{name}"] = arr
        np.savez(BASEDIR / f"{args.output_dir}/rotations.{dim}.npz", **flat) #npz save?

if __name__ == "__main__":
     main()


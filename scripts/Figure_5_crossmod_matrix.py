#!/usr/bin/env python
# Full cross-modality BA matrix, every ordered pair among RNA/Meth/RPPA/BulkFormer/GigaPath

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from embkit import dataframe_tensor, get_device
from embkit.align import procrustes_scale
from embkit.factory import Layer, LayerList
from embkit.models.ffnn import FFNN
from embkit.optimize import fit as fit_ffnn

sys.path.append(os.path.abspath(".."))
import common
import crossmod_common as cc

BASEDIR = Path(__file__).parent


def get_args():
    parser = argparse.ArgumentParser(description="Direct-transform embedding-space delta-BA for one source->target modality pair (Fig5).")
    parser.add_argument("-s", "--source", required=True, choices=sorted(cc.MODALITY_SPECS), help="Source modality (encode-from).")
    parser.add_argument("-t", "--target", required=True, choices=sorted(cc.MODALITY_SPECS), help="Target modality (translate-into, then classify).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Random seeds for anchor sampling and RF training.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of Procrustes anchors (default: 400).")
    parser.add_argument("--n-splits", type=int, default=3, help="Tissue-stratified fold count (default: 3, matches Fig4).")
    parser.add_argument("-o", "--output-dir", type=str, default="../results/crossmod_matrix", help="Directory for JSON + the shared results parquet.")
    parser.add_argument("--condition", type=str, default="procrustes_scale", help="Recorded in the output table. The _centered sibling script passes 'procrustes_centered'.")
    parser.add_argument("--isect-dim", type=int, default=None, help="Use this shared dim for RNA/Meth/RPPA instead of the default (sweep all dims for RNA/Meth/RPPA pairs, closest-to-native for pairs with a fixed-dim modality).")
    parser.add_argument("--no-rotation", action="store_true", help="Baseline: score the unrotated (zero-padded) source directly, recorded as condition 'no_rotation'.")
    parser.add_argument("--ffnn", choices=["anchors", "full_pool"], default=None, help="Baseline: train a direct source->target FFNN per fold instead of Procrustes. Same architecture/optimizer as Figure_4_crossmod_ffnn.py's embedded-space FFNN (5120/1024 hidden, Adam lr=1e-3, 100 epochs). 'anchors' trains on the same --anchors-capped sample used for the Procrustes fit (condition 'ffnn'); 'full_pool' trains on the fold's entire training pool (condition 'ffnn_full_pool').")
    return parser.parse_args()


def rotate(source_vals, R, k):
    return source_vals.dot(R) * k


FFNN_HIDDEN = [5120, 1024]  # matches Figure_4_crossmod_ffnn.py's embedded_layers
FFNN_EPOCHS = 100
FFNN_DEVICE = get_device()


def fit_and_apply_ffnn(src, tgt, train_ids, seed):
    torch.manual_seed(seed)
    # No activation on the output layer: embeddings are real-valued (~50% negative entries),
    # unlike Kaden's original MinMax-normalized [0,1] raw-feature targets where ReLU-on-output
    # was a harmless no-op. Hidden layers keep the default ReLU.
    model = FFNN(src.shape[1], tgt.shape[1], LayerList([Layer(u) for u in FFNN_HIDDEN] + [Layer(tgt.shape[1], activation=None)]))
    # Anchor tensors stay on CPU (pinned by the DataLoader) so fit() can move each batch to
    # FFNN_DEVICE itself; pin_memory can't pin a tensor that's already on the GPU.
    fit_ffnn(model, dataframe_tensor(src.loc[train_ids], device="cpu"), dataframe_tensor(tgt.loc[train_ids], device="cpu"),
             epochs=FFNN_EPOCHS, device=FFNN_DEVICE, progress=False)
    model.eval()
    with torch.no_grad():
        pred = model(dataframe_tensor(src, device=FFNN_DEVICE)).cpu().numpy()
    return pd.DataFrame(pred, index=src.index)


def run_pair(source, target, source_dim, target_dim, seeds, n_anchors, n_splits,
             tcgaTypes, tissueMap_all, master_cohort, master_folds, condition, output_dir, no_rotation=False, ffnn=None):
    print(f"=== {source} (dim {source_dim}) -> {target} (dim {target_dim}), condition={condition} ===")
    source_table = cc.load_modality_table(source, dim=source_dim, seed=seeds[0], fold=0)
    target_table = cc.load_modality_table(target, dim=target_dim, seed=seeds[0], fold=0)

    needs_slides = (source == "gigapath") or (target == "gigapath")
    slide_to_patient = cc.gigapath_slide_to_patient() if needs_slides else None

    if needs_slides:
        patient_cov = master_cohort
        if source != "gigapath":
            patient_cov = patient_cov.intersection(source_table.index)
        if target != "gigapath":
            patient_cov = patient_cov.intersection(target_table.index)
        covered_patients = patient_cov[patient_cov.isin(slide_to_patient.to_numpy())]

        sample_index = cc.expand_to_slides(covered_patients, slide_to_patient)

        source_table = (source_table.loc[sample_index] if source == "gigapath"
                         else cc.broadcast_to_slides(source_table.loc[covered_patients], sample_index, slide_to_patient))
        target_table = (target_table.loc[sample_index] if target == "gigapath"
                         else cc.broadcast_to_slides(target_table.loc[covered_patients], sample_index, slide_to_patient))
        tissueMap_pair = cc.broadcast_to_slides(tissueMap_all.loc[covered_patients], sample_index, slide_to_patient)
        tcgaTypes_pair = cc.broadcast_to_slides(tcgaTypes.loc[covered_patients], sample_index, slide_to_patient)
    else:
        sample_index = master_cohort.intersection(source_table.index).intersection(target_table.index)
        source_table = source_table.loc[sample_index]
        target_table = target_table.loc[sample_index]
        tissueMap_pair = tissueMap_all.loc[sample_index]
        tcgaTypes_pair = tcgaTypes.loc[sample_index]

    tissues = tissueMap_pair.unique()
    print(f"  {len(sample_index)} samples ({len(tissues)} tissues) available for this pair")

    a_np, b_np = cc.pad_to_match(source_table.to_numpy(), target_table.to_numpy())
    padded = (a_np.shape[1] != source_table.shape[1]) or (b_np.shape[1] != target_table.shape[1])
    source_table = pd.DataFrame(a_np, index=source_table.index)
    target_table = pd.DataFrame(b_np, index=target_table.index)

    def fold_view(name, dim, base, seed, fold):
        if not cc.is_per_fold(name):
            return base
        t = cc.load_modality_table(name, dim=dim, seed=seed, fold=fold)
        t = (cc.broadcast_to_slides(t.loc[covered_patients], sample_index, slide_to_patient)
             if needs_slides else t.loc[sample_index])
        return pd.DataFrame(np.pad(t.to_numpy(), ((0, 0), (0, base.shape[1] - t.shape[1]))), index=t.index)

    all_results = {}
    for seed in seeds:
        print(f"  seed {seed}")
        np.random.seed(seed)
        source_folds = [fold_view(source, source_dim, source_table, seed, f) for f in range(n_splits)]
        target_folds = [fold_view(target, target_dim, target_table, seed, f) for f in range(n_splits)]
        folds_by_tissue = cc.folds_for_pair(
            master_folds, seed, tissues, tissueMap_pair,
            slide_to_patient=slide_to_patient if needs_slides else None)

        train_pool_by_fold = [pd.Index([]) for _ in range(n_splits)]
        for t in tissues:
            curSet = tissueMap_pair[tissueMap_pair == t].index
            for fold_i, (train_pos, _test_pos) in enumerate(folds_by_tissue[t]):
                train_pool_by_fold[fold_i] = train_pool_by_fold[fold_i].union(curSet[train_pos])

        rotated_frames = []
        for fold_i in range(n_splits):
            if no_rotation:
                rotated_frames.append(source_folds[fold_i])
                continue
            src, tgt = source_folds[fold_i], target_folds[fold_i]
            pool = train_pool_by_fold[fold_i]
            k_anchors = min(n_anchors, len(pool))
            if k_anchors < n_anchors:
                print(f"    [warn] fold {fold_i}: only {k_anchors} train samples available (<{n_anchors} requested anchors)")
            anchor_ids = np.random.choice(pool, k_anchors, replace=False)

            if ffnn:
                train_ids = anchor_ids if ffnn == "anchors" else pool
                print(f"    fold {fold_i}: training FFNN on {len(train_ids)} {ffnn} samples")
                rotated_frames.append(fit_and_apply_ffnn(src, tgt, train_ids, seed=seed * 1000 + fold_i))
                continue

            R, k, _ = procrustes_scale(src.loc[anchor_ids].to_numpy(), tgt.loc[anchor_ids].to_numpy())
            rotated = rotate(src.to_numpy(), R, k)
            rotated_frames.append(pd.DataFrame(rotated, index=src.index))

        all_results[str(seed)] = common.train_rfs_calc_ba(
            training_df=target_folds,
            transfer_frames=rotated_frames,
            tissues=tissues,
            tissueMap=tissueMap_pair,
            tcgaTypes=tcgaTypes_pair,
            folds_by_tissue=folds_by_tissue,
            rand_seed=seed)

    os.makedirs(output_dir, exist_ok=True)
    tag = f"{source}_to_{target}.src{source_dim}.tgt{target_dim}.{condition}"
    with open(Path(output_dir) / f"{tag}.json", "wt") as handle:
        json.dump(all_results, handle)

    df = cc.results_to_df(all_results, source=source, target=target,
                           source_dim=source_dim, target_dim=target_dim,
                           padded=padded, condition=condition)

    # One file per (pair, dims, condition) keeps concurrent SLURM array tasks
    # from racing on a shared file; combine_crossmod_results.py merges them.
    parquet_path = Path(output_dir) / f"{tag}.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"  wrote {len(df)} rows -> {parquet_path}")


def main():
    args = get_args()
    tcgaTypes = common.load_tcga_types()
    tissueMap_all = tcgaTypes.map(lambda x: x.split("_")[0])
    master_cohort = cc.load_modality_table("rna", dim=64).index
    master_folds = cc.build_master_folds(tcgaTypes, tissueMap_all, master_cohort, args.seeds, n_splits=args.n_splits)

    if args.no_rotation and args.ffnn:
        raise SystemExit("--no-rotation and --ffnn are mutually exclusive")
    ffnn_condition = {"anchors": "ffnn", "full_pool": "ffnn_full_pool"}.get(args.ffnn)
    condition = "no_rotation" if args.no_rotation else ffnn_condition if args.ffnn else args.condition
    for source_dim, target_dim in cc.resolve_dim_grid(args.source, args.target, args.isect_dim):
        run_pair(args.source, args.target, source_dim, target_dim, args.seeds,
                  args.anchors, args.n_splits, tcgaTypes, tissueMap_all,
                  master_cohort, master_folds, condition, args.output_dir, args.no_rotation, args.ffnn)


if __name__ == "__main__":
    main()

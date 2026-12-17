#!/usr/bin/env python

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from embkit import get_device
from embkit.align import procrustes_scale_centered

sys.path.append(os.path.abspath(".."))
import common
import cross_modality_matrix_common as cc

BASEDIR = Path(__file__).parent
DEVICE = get_device()


def get_args():
    parser = argparse.ArgumentParser(description="Centered-Procrustes mirror of cross_modality_matrix_transform.py (procrustes_scale_centered instead of procrustes_scale).")
    parser.add_argument("-s", "--source", required=True, choices=sorted(cc.MODALITY_SPECS), help="Source modality (encode-from).")
    parser.add_argument("-t", "--target", required=True, choices=sorted(cc.MODALITY_SPECS), help="Target modality (translate-into, then classify).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Random seeds for anchor sampling and RF training.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of Procrustes anchors (default: 400).")
    parser.add_argument("--n-splits", type=int, default=3, help="Tissue-stratified fold count (default: 3, matches Fig4).")
    parser.add_argument("-o", "--output-dir", type=str, default="../results/crossmod_matrix", help="Directory for JSON + the shared results parquet.")
    parser.add_argument("--condition", type=str, default="procrustes_centered", help="Recorded in the output table.")
    parser.add_argument("--isect-dim", type=int, default=None, help="Use this shared dim for RNA/Meth/RPPA instead of the default (sweep all dims for RNA/Meth/RPPA pairs, closest-to-native for pairs with a fixed-dim modality).")
    parser.add_argument("--decoder-dir", type=str, default=None, help="If given and the target has a decoder (rna/meth/rppa), also decode the rotated embedding and the true target embedding through the target's VAE decoder, then train/evaluate a second RF classifier in that raw/decoded feature space. Written as a sibling condition '<condition>_decoded'.")
    return parser.parse_args()


def rotate(source_vals, R, k, Xmean, Ymean):
    return (source_vals - Xmean).dot(R) * k + Ymean


def run_pair(source, target, source_dim, target_dim, seeds, n_anchors, n_splits,
             tcgaTypes, tissueMap_all, master_cohort, master_folds, condition, output_dir, decoder_dir=None):
    print(f"=== {source} (dim {source_dim}) -> {target} (dim {target_dim}), condition={condition} ===")

    decoder = None
    if decoder_dir is not None and cc.has_decoder(target):
        print(f"  loading {target} decoder from {decoder_dir}")
        decoder = cc.load_decoder(target, target_dim, decoder_dir, device=DEVICE, dtype=torch.float32)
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
    all_results_decoded = {} if decoder is not None else None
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
        decoded_rotated_frames = [] if decoder is not None else None
        decoded_target_folds = [] if decoder is not None else None
        for fold_i in range(n_splits):
            pool = train_pool_by_fold[fold_i]
            k_anchors = min(n_anchors, len(pool))
            if k_anchors < n_anchors:
                print(f"    [warn] fold {fold_i}: only {k_anchors} train samples available (<{n_anchors} requested anchors)")
            anchor_ids = np.random.choice(pool, k_anchors, replace=False)

            src, tgt = source_folds[fold_i], target_folds[fold_i]
            R, k, Xmean, Ymean, _S = procrustes_scale_centered(
                src.loc[anchor_ids].to_numpy(), tgt.loc[anchor_ids].to_numpy())
            rotated = rotate(src.to_numpy(), R, k, Xmean, Ymean)
            transferred = pd.DataFrame(rotated, index=src.index)
            rotated_frames.append(transferred)

            if decoder is not None:
                print(f"    fold {fold_i}: decoding rotation and native {target} through its VAE decoder")
                decoded_rotated_frames.append(cc.decode_to_raw(decoder, transferred, device=DEVICE, dtype=torch.float32))
                decoded_target_folds.append(cc.decode_to_raw(decoder, tgt, device=DEVICE, dtype=torch.float32))

        all_results[str(seed)] = common.train_rfs_calc_ba(
            training_df=target_folds,
            transfer_frames=rotated_frames,
            tissues=tissues,
            tissueMap=tissueMap_pair,
            tcgaTypes=tcgaTypes_pair,
            folds_by_tissue=folds_by_tissue,
            rand_seed=seed)

        if decoder is not None:
            all_results_decoded[str(seed)] = common.train_rfs_calc_ba(
                training_df=decoded_target_folds,
                transfer_frames=decoded_rotated_frames,
                tissues=tissues,
                tissueMap=tissueMap_pair,
                tcgaTypes=tcgaTypes_pair,
                folds_by_tissue=folds_by_tissue,
                rand_seed=seed)

    os.makedirs(output_dir, exist_ok=True)

    def write_results(results, condition_name):
        tag = f"{source}_to_{target}.src{source_dim}.tgt{target_dim}.{condition_name}"
        with open(Path(output_dir) / f"{tag}.json", "wt") as handle:
            json.dump(results, handle)
        df = cc.results_to_df(results, source=source, target=target,
                               source_dim=source_dim, target_dim=target_dim,
                               padded=padded, condition=condition_name)
        # One file per (pair, dims, condition) keeps concurrent SLURM array tasks
        # from racing on a shared file; combine_crossmod_results.py merges them.
        parquet_path = Path(output_dir) / f"{tag}.parquet"
        df.to_parquet(parquet_path, index=False)
        print(f"  wrote {len(df)} rows -> {parquet_path}")

    write_results(all_results, condition)
    if decoder is not None:
        write_results(all_results_decoded, f"{condition}_decoded")


def main():
    args = get_args()
    tcgaTypes = common.load_tcga_types()
    tissueMap_all = tcgaTypes.map(lambda x: x.split("_")[0])
    master_cohort = cc.load_modality_table("rna", dim=64).index
    master_folds = cc.build_master_folds(tcgaTypes, tissueMap_all, master_cohort, args.seeds, n_splits=args.n_splits)

    for source_dim, target_dim in cc.resolve_dim_grid(args.source, args.target, args.isect_dim):
        run_pair(args.source, args.target, source_dim, target_dim, args.seeds,
                  args.anchors, args.n_splits, tcgaTypes, tissueMap_all,
                  master_cohort, master_folds, args.condition, args.output_dir, args.decoder_dir)


if __name__ == "__main__":
    main()

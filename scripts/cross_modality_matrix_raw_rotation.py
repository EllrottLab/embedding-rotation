#!/usr/bin/env python
# Rotation half of the input-space comparison: embed -> rotate -> decode, scored against the REAL raw
# target features (not decode(native embedding), which is what procrustes_centered_decoded uses).
# That distinction matters: scoring rotation against the decoder's own reconstruction cancels the
# decoder's error out of both sides, while the raw FFNN it's compared against gets no such break.
# Sibling of cross_modality_matrix_raw_ffnn.py, sharing its cohort and fold conventions so the two input-space bars
# are directly comparable.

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
from embkit.files import H5Reader

sys.path.append(os.path.abspath(".."))
import common
import cross_modality_matrix_common as cc

TARGET_MODALITIES = ["rna", "meth", "rppa"]
SOURCE_MODALITIES = ["rna", "meth", "rppa", "bf93m"]
RAW_FILES = {"rna": "data/tcga.tumor.hugo.tsv", "rppa": "data/rppa.tsv"}
LOADERS = {"rna": common.load_tcga_rna, "meth": common.load_tcga_meth, "rppa": common.load_tcga_rppa}

DEVICE = get_device()


def get_args():
    parser = argparse.ArgumentParser(description="Embed -> rotate -> decode, scored against the real raw target features (input-space comparison, rotation half).")
    parser.add_argument("-s", "--source", required=True, choices=SOURCE_MODALITIES)
    parser.add_argument("-t", "--target", required=True, choices=TARGET_MODALITIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112])
    parser.add_argument("-a", "--anchors", type=int, default=400)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--isect-dim", type=int, default=512)
    parser.add_argument("--decoder-dir", type=str, default="../models/allmodels")
    parser.add_argument("-o", "--output-dir", type=str, default="../results/crossmod_matrix")
    parser.add_argument("--condition", type=str, default="rotation_raw")
    return parser.parse_args()


def raw_modality_index(name):
    """One raw modality's patient barcodes without reading its data matrix."""
    basedir = Path(common.BASEDIR)
    if name == "meth":
        idx = H5Reader(str(basedir / "data/tcga_HM450.hdf5"), "hm450").index
    else:
        idx = pd.read_csv(basedir / RAW_FILES[name], sep="\t", usecols=[0], index_col=0).index
    idx = pd.Index(idx).map(lambda x: x[:12])
    return idx[~idx.duplicated(keep="first")]


def rotate(source_vals, R, k, Xmean, Ymean):
    return (source_vals - Xmean).dot(R) * k + Ymean


def main():
    args = get_args()
    if args.source == args.target:
        raise SystemExit("source and target must differ")

    print(f"=== {args.source} (embed->rotate->decode) -> {args.target} (real raw), condition={args.condition} ===")
    tcgaTypes = common.load_tcga_types()
    tissueMap_all = tcgaTypes.map(lambda x: x.split("_")[0])

    source_dim, target_dim = cc.resolve_dim_grid(args.source, args.target, args.isect_dim)[0]
    source_table = cc.load_modality_table(args.source, dim=source_dim, seed=args.seeds[0], fold=0)
    target_table = cc.load_modality_table(args.target, dim=target_dim, seed=args.seeds[0], fold=0)

    # Same raw 3-way cohort cross_modality_matrix_raw_ffnn.py uses, further restricted to patients
    # that also have embeddings (needed to rotate); 25 raw-cohort patients lack them.
    sample_index = tcgaTypes.index
    for name in LOADERS:
        sample_index = sample_index.intersection(raw_modality_index(name))
    sample_index = sample_index.intersection(source_table.index).intersection(target_table.index)

    raw_target = LOADERS[args.target]().loc[sample_index]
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

    print(f"  loading {args.target} decoder from {args.decoder_dir}")
    decoder = cc.load_decoder(args.target, target_dim, args.decoder_dir, device=DEVICE, dtype=torch.float32)

    # The decoder can only emit the feature set its VAE was trained on, which isn't identical to
    # the GDC-fetched raw table's (overlapping but separately derived gene sets). Score both sides
    # on the shared features. This never came up for procrustes_centered_decoded because there
    # both sides came out of the decoder and matched trivially.
    decoder_features = pd.Index(getattr(decoder, "features", []))
    if len(decoder_features) == 0:
        raise SystemExit(f"{args.target} decoder exposes no feature names; cannot align to the raw table")
    shared_features = decoder_features.intersection(raw_target.columns)
    print(f"  features: decoder={len(decoder_features)}, raw={raw_target.shape[1]}, shared={len(shared_features)}")
    raw_target = raw_target[shared_features]

    master_folds = cc.build_master_folds(tcgaTypes_pair, tissueMap_pair, sample_index, args.seeds, n_splits=args.n_splits)

    all_results = {}
    for seed in args.seeds:
        print(f"  seed {seed}")
        np.random.seed(seed)
        folds_by_tissue = cc.folds_for_pair(master_folds, seed, tissues, tissueMap_pair)

        train_pool_by_fold = [pd.Index([]) for _ in range(args.n_splits)]
        for t in tissues:
            curSet = tissueMap_pair[tissueMap_pair == t].index
            for fold_i, (train_pos, _test_pos) in enumerate(folds_by_tissue[t]):
                train_pool_by_fold[fold_i] = train_pool_by_fold[fold_i].union(curSet[train_pos])

        decoded_frames, target_folds = [], []
        for fold_i in range(args.n_splits):
            pool = train_pool_by_fold[fold_i]
            k_anchors = min(args.anchors, len(pool))
            if k_anchors < args.anchors:
                print(f"    [warn] fold {fold_i}: only {k_anchors} train samples available (<{args.anchors} requested anchors)")
            anchor_ids = np.random.choice(pool, k_anchors, replace=False)

            R, k, Xmean, Ymean, _S = procrustes_scale_centered(
                source_table.loc[anchor_ids].to_numpy(), target_table.loc[anchor_ids].to_numpy())
            transferred = pd.DataFrame(rotate(source_table.to_numpy(), R, k, Xmean, Ymean), index=source_table.index)

            print(f"    fold {fold_i}: rotating on {k_anchors} anchors, decoding through the {args.target} decoder")
            decoded = cc.decode_to_raw(decoder, transferred, device=DEVICE, dtype=torch.float32)
            decoded_frames.append(decoded[shared_features])
            target_folds.append(raw_target)

        all_results[str(seed)] = common.train_rfs_calc_ba(
            training_df=target_folds,
            transfer_frames=decoded_frames,
            tissues=tissues,
            tissueMap=tissueMap_pair,
            tcgaTypes=tcgaTypes_pair,
            folds_by_tissue=folds_by_tissue,
            rand_seed=seed)

    os.makedirs(args.output_dir, exist_ok=True)
    tag = f"{args.source}_to_{args.target}.raw.{args.condition}"
    with open(Path(args.output_dir) / f"{tag}.json", "wt") as handle:
        json.dump(all_results, handle)
    df = cc.results_to_df(all_results, source=args.source, target=args.target,
                           source_dim=source_dim, target_dim=target_dim, padded=padded, condition=args.condition)
    parquet_path = Path(args.output_dir) / f"{tag}.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"  wrote {len(df)} rows -> {parquet_path}")


if __name__ == "__main__":
    main()

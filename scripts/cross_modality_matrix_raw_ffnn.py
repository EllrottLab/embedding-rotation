#!/usr/bin/env python
# Raw-to-raw FFNN baseline for the input-space comparison: source raw features -> target raw
# features directly, no autoencoder anywhere, scored against the real raw target features.
# BF-93M has no raw space of its own (it's a fixed encoder's output over raw RNA), so its
# "raw source" is raw RNA, so bf93m pairs intentionally collapse onto the matching rna pairs.

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from embkit import dataframe_tensor, get_device
from embkit.factory import Layer, LayerList
from embkit.models.ffnn import FFNN
from embkit.optimize import fit as fit_ffnn

sys.path.append(os.path.abspath(".."))
import common
import cross_modality_matrix_common as cc

TARGET_MODALITIES = ["rna", "meth", "rppa"]
SOURCE_MODALITIES = ["rna", "meth", "rppa", "bf93m"]

LOADERS = {"rna": common.load_tcga_rna, "meth": common.load_tcga_meth, "rppa": common.load_tcga_rppa}


def resolve_modality(name):
    """bf93m has no raw space of its own -- its raw stand-in is raw rna."""
    return "rna" if name == "bf93m" else name


def modality_index(name):
    """Just one modality's patient barcodes, without reading its data matrix -- lets every pair
    share the same rna/meth/rppa cohort (as load_tcga_all() gave) without paying to load all
    three tables. Normalization mirrors the matching common.load_tcga_* loader."""
    basedir = Path(common.BASEDIR)
    if name == "meth":
        from embkit.files import H5Reader
        idx = H5Reader(str(basedir / "data/tcga_HM450.hdf5"), "hm450").index
    else:
        filename = "data/tcga.tumor.hugo.tsv" if name == "rna" else "data/rppa.tsv"
        idx = pd.read_csv(basedir / filename, sep="\t", usecols=[0], index_col=0).index
    idx = pd.Index(idx).map(lambda x: x[:12])
    return idx[~idx.duplicated(keep="first")]

# The input-space figure filters on source_dim/target_dim == 512; this condition's features aren't actually
# at that width, but tagging it 512 anyway lets it pass that filter like the _decoded conditions do.
TAG_DIM = 512

FFNN_HIDDEN = [5120, 1024]  # matches cross_modality_matrix_transform.py's embedding-space FFNN
FFNN_EPOCHS = 100
FFNN_DEVICE = get_device()


def get_args():
    parser = argparse.ArgumentParser(description="Raw-to-raw FFNN: source raw features -> target raw features directly, scored against the real raw target features.")
    parser.add_argument("-s", "--source", required=True, choices=SOURCE_MODALITIES)
    parser.add_argument("-t", "--target", required=True, choices=TARGET_MODALITIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112])
    parser.add_argument("-a", "--anchors", type=int, default=400)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("-o", "--output-dir", type=str, default="../results/crossmod_matrix")
    parser.add_argument("--condition", type=str, default="ffnn_raw")
    return parser.parse_args()


def fit_and_apply_ffnn(src, tgt, train_ids, seed):
    torch.manual_seed(seed)
    # LayerList.build() auto-appends its own Linear(cur_dim -> output_dim) output layer, so only
    # the hidden layers go here. Including an extra Layer(tgt.shape[1]) (as the embedding-space
    # script once did) builds a redundant hidden layer of that width, THEN the auto-appended output
    # layer on top of it; for a small embedding dim that's unnoticeable, but for raw Meth's
    # 385,475-wide target it's a 385475x385475 Linear layer (~148B params) that OOMs outright.
    model = FFNN(src.shape[1], tgt.shape[1], LayerList([Layer(u) for u in FFNN_HIDDEN]))
    fit_ffnn(model, dataframe_tensor(src.loc[train_ids], device="cpu"), dataframe_tensor(tgt.loc[train_ids], device="cpu"),
             epochs=FFNN_EPOCHS, device=FFNN_DEVICE, progress=False)
    model.eval()
    with torch.no_grad():
        pred = model(dataframe_tensor(src, device=FFNN_DEVICE)).cpu().numpy()
    return pd.DataFrame(pred, index=src.index)


def main():
    args = get_args()
    if args.source == args.target:
        raise SystemExit("source and target must differ")

    print(f"=== {args.source} (raw) -> {args.target} (raw), condition={args.condition} ===")
    print(f"device={FFNN_DEVICE}, cuda_available={torch.cuda.is_available()}")
    tcgaTypes = common.load_tcga_types()
    tissueMap_all = tcgaTypes.map(lambda x: x.split("_")[0])

    # Only load the modality (or two) this pair actually needs; load_tcga_all() pulls in
    # all three unconditionally, including the 19.8GB Meth table even for pairs that never
    # touch it, which is most of why "cheap" pairs were OOMing at memory budgets that were
    # otherwise plenty.
    needed = {resolve_modality(args.source), resolve_modality(args.target)}
    loaded = {name: LOADERS[name]() for name in needed}

    src_table = loaded[resolve_modality(args.source)]
    tgt_table = loaded[resolve_modality(args.target)]

    # Every pair scores on the same rna/meth/rppa/label cohort, so the four input-space bars stay
    # comparable to each other and to the embedding-space conditions (which share one isect).
    sample_index = tcgaTypes.index
    for name in LOADERS:
        sample_index = sample_index.intersection(loaded[name].index if name in loaded else modality_index(name))
    src_table = src_table.loc[sample_index]
    tgt_table = tgt_table.loc[sample_index]
    tissueMap_pair = tissueMap_all.loc[sample_index]
    tcgaTypes_pair = tcgaTypes.loc[sample_index]
    tissues = tissueMap_pair.unique()
    print(f"  {len(sample_index)} samples ({len(tissues)} tissues) available for this pair")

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

        transferred_frames, target_folds = [], []
        for fold_i in range(args.n_splits):
            pool = train_pool_by_fold[fold_i]
            k_anchors = min(args.anchors, len(pool))
            if k_anchors < args.anchors:
                print(f"    [warn] fold {fold_i}: only {k_anchors} train samples available (<{args.anchors} requested anchors)")
            anchor_ids = np.random.choice(pool, k_anchors, replace=False)

            print(f"    fold {fold_i}: training raw-to-raw FFNN on {k_anchors} anchors")
            transferred_frames.append(fit_and_apply_ffnn(src_table, tgt_table, anchor_ids, seed=seed * 1000 + fold_i))
            target_folds.append(tgt_table)

        all_results[str(seed)] = common.train_rfs_calc_ba(
            training_df=target_folds,
            transfer_frames=transferred_frames,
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
                           source_dim=TAG_DIM, target_dim=TAG_DIM, padded=False, condition=args.condition)
    parquet_path = Path(args.output_dir) / f"{tag}.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"  wrote {len(df)} rows -> {parquet_path}")


if __name__ == "__main__":
    main()

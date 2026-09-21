"""Fig5-protocol subtype BA for two embedding DataFrames, so notebook BA matches the Fig5 heatmap."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from embkit.align import procrustes_scale

import common
import crossmod_common as cc

_MASTER_CACHE = {}


def _master(seeds, n_splits):
    key = (tuple(seeds), n_splits)
    if key not in _MASTER_CACHE:
        types = common.load_tcga_types()
        tissue = types.map(lambda x: x.split("_")[0])
        cohort = cc.load_modality_table("rna", dim=64).index
        _MASTER_CACHE[key] = (types, tissue, cohort, cc.build_master_folds(types, tissue, cohort, seeds, n_splits))
    return _MASTER_CACHE[key]


def subtype_ba(source_df, target_df, n_anchors=400, seeds=(42,), rotation="scale", n_splits=3):
    """Within-tissue subtype BA on the Fig5 master cohort and folds. An RF trained on
    target_df is scored on held-out target_df (test_balanced) and on source_df rotated into
    target space (transfer_test_balanced). rotation is "scale" (Procrustes) or "none".
    Returns one row per (seed, tissue, fold), with the held-out embedding RMSD per (seed, fold)."""
    types, tissue, cohort, master_folds = _master(seeds, n_splits)
    idx = cohort.intersection(source_df.index).intersection(target_df.index)
    a, b = cc.pad_to_match(source_df.loc[idx].to_numpy(), target_df.loc[idx].to_numpy())
    src, tgt = pd.DataFrame(a, index=idx), pd.DataFrame(b, index=idx)
    tissue_pair, types_pair = tissue.loc[idx], types.loc[idx]
    tissues = tissue_pair.unique()

    rows = []
    for seed in seeds:
        np.random.seed(seed)
        folds_by_tissue = cc.folds_for_pair(master_folds, seed, tissues, tissue_pair)
        train_pool = [pd.Index([]) for _ in range(n_splits)]
        test_pool = [pd.Index([]) for _ in range(n_splits)]
        for t in tissues:
            cur = tissue_pair[tissue_pair == t].index
            for fold_i, (train_pos, test_pos) in enumerate(folds_by_tissue[t]):
                train_pool[fold_i] = train_pool[fold_i].union(cur[train_pos])
                test_pool[fold_i] = test_pool[fold_i].union(cur[test_pos])

        frames, rmsds = [], []
        for fold_i in range(n_splits):
            if rotation == "scale":
                anchor_ids = np.random.choice(train_pool[fold_i], min(n_anchors, len(train_pool[fold_i])), replace=False)
                R, k, _ = procrustes_scale(src.loc[anchor_ids].to_numpy(), tgt.loc[anchor_ids].to_numpy())
                frame = pd.DataFrame(src.to_numpy().dot(R) * k, index=src.index)
            else:
                frame = src
            frames.append(frame)
            rmsds.append(common.rmsd(tgt.loc[test_pool[fold_i]].to_numpy(), frame.loc[test_pool[fold_i]].to_numpy()))

        res = common.train_rfs_calc_ba(tgt, frames, tissues, tissue_pair, types_pair, folds_by_tissue, seed)
        for t, folds in res.items():
            for fold_i, fold in enumerate(folds):
                rows.append({"seed": seed, "tissue": t, "fold": fold_i,
                             "test_balanced": fold["test_balanced"],
                             "transfer_test_balanced": fold["transfer_test_balanced"],
                             "rmsd": rmsds[fold_i]})
    return pd.DataFrame(rows)


def fold_means(df, col):
    """Per (seed, fold) mean of col over tissues, as a list."""
    return df.groupby(["seed", "fold"])[col].mean().tolist()

"""Shared helpers for Figure_5_crossmod_matrix.py and its _centered sibling."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

BASEDIR = Path(__file__).parent

ISECT_DIMS = [64, 128, 256, 512, 768, 1024, 1280]

# kind="vae_isect": flexible dim (one of ISECT_DIMS), rna/meth/rppa pre-intersected
# to the same 5,120-patient cohort. kind="bulkformer"/"gigapath": fixed native dim.
MODALITY_SPECS = {
    "rna":      {"kind": "vae_isect", "file_stub": "tcga.rna.isect"},
    "meth":     {"kind": "vae_isect", "file_stub": "tcga.hm450.isect"},
    "rppa":     {"kind": "vae_isect", "file_stub": "tcga.rppa.isect"},
    "bf37m":    {"kind": "bulkformer", "dim": 128, "file": "tcga.rna_tumor.bulkformer37m.embeddings.tsv"},
    "bf50m":    {"kind": "bulkformer", "dim": 256, "file": "tcga.rna_tumor.bulkformer50m.embeddings.tsv"},
    "bf93m":    {"kind": "bulkformer", "dim": 512, "file": "tcga.rna_tumor.bulkformer93m.embeddings.tsv"},
    "bf127m":   {"kind": "bulkformer", "dim": 640, "file": "tcga.rna_tumor.bulkformer127m.embeddings.tsv"},
    "bf147m":   {"kind": "bulkformer", "dim": 640, "file": "tcga.rna_tumor.bulkformer147m.embeddings.tsv"},
    "gigapath": {"kind": "gigapath", "dim": 768, "file": "provgigapath_embeddings_with_metadata.parquet"},
    "gigapath_attn": {"kind": "gigapath_attn", "dim": 768, "dir": "gigapath_attn"},
}

DECODABLE_MODALITIES = {"rna", "meth", "rppa"}  # the AE-isect family


def has_decoder(name):
    return name in DECODABLE_MODALITIES


def decoder_path(modality, dim, models_dir):
    """modality.upper() matches the shipped checkpoint names exactly (TCGA-RNA-AE-512.model, etc.)."""
    return Path(models_dir) / f"TCGA-{modality.upper()}-AE-{dim}.model"


def load_decoder(modality, dim, models_dir, device=None, dtype=None):
    """Loads a modality's pretrained VAE (only the .decoder half is used, for the decode-and-classify
    comparison in fig57). modality must be one with a decoder (see has_decoder/DECODABLE_MODALITIES)."""
    import embkit.models.vae.vae  # noqa: F401 -- registers BaseVAE with embkit.factory's CLASS_REGISTRY
    from embkit import factory
    model = factory.load(str(decoder_path(modality, dim, models_dir)), device=device, dtype=dtype)
    model.eval()
    return model


def decode_to_raw(model, df, device=None, dtype=None):
    """Runs a modality's embedding table through its VAE decoder, returning a raw-feature-space
    DataFrame with the same row index (and the decoder's own feature names as columns, if available)."""
    import torch
    from embkit import dataframe_tensor, tensor_dataframe
    with torch.no_grad():
        raw = model.decoder(dataframe_tensor(df, device=device, dtype=dtype))
    columns = getattr(model, "features", None)
    return tensor_dataframe(raw, index=df.index, columns=columns)


def is_fixed_dim(name):
    return MODALITY_SPECS[name]["kind"] != "vae_isect"


def closest_isect_dim(native_dim):
    """Nearest isect dim to a fixed-dim modality's native dim. Ties break
    toward the larger dim so pairing only ever zero-pads, never truncates."""
    return min(ISECT_DIMS, key=lambda d: (abs(d - native_dim), -d))


def resolve_dim_grid(source, target, isect_dim=None):
    """(source_dim, target_dim) combos to run for a pair. Both fixed-dim:
    single combo at native dims. One fixed: flexible side uses the isect dim
    closest to the fixed side, or isect_dim if given. Both flexible: sweep all
    7 shared isect dims at matched dims (or just isect_dim if given); picking
    a "best dim" is left to downstream analysis."""
    if isect_dim is not None and isect_dim not in ISECT_DIMS:
        raise ValueError(f"isect_dim must be one of {ISECT_DIMS}, got {isect_dim!r}")
    src_fixed, tgt_fixed = is_fixed_dim(source), is_fixed_dim(target)
    if src_fixed and tgt_fixed:
        return [(MODALITY_SPECS[source]["dim"], MODALITY_SPECS[target]["dim"])]
    if src_fixed and not tgt_fixed:
        native = MODALITY_SPECS[source]["dim"]
        return [(native, isect_dim or closest_isect_dim(native))]
    if tgt_fixed and not src_fixed:
        native = MODALITY_SPECS[target]["dim"]
        return [(isect_dim or closest_isect_dim(native), native)]
    return [(d, d) for d in ISECT_DIMS if isect_dim in (None, d)]


def is_per_fold(name):
    return MODALITY_SPECS[name]["kind"] == "gigapath_attn"


def load_modality_table(name, dim=None, seed=None, fold=None):
    """Load one modality's embedding table: a plain numeric DataFrame indexed
    by sample ID (patient barcode for everything except GigaPath, which is
    indexed by the parquet's unique per-slide `filename`)."""
    spec = MODALITY_SPECS[name]
    if spec["kind"] == "vae_isect":
        if dim not in ISECT_DIMS:
            raise ValueError(f"{name}: dim must be one of {ISECT_DIMS}, got {dim!r}")
        path = BASEDIR / "data" / f"{spec['file_stub']}.{dim}.embeddings.tsv"
        return pd.read_csv(path, sep="\t", index_col=0)
    if spec["kind"] == "bulkformer":
        path = BASEDIR / "data" / spec["file"]
        return pd.read_csv(path, sep="\t", index_col=0)
    if spec["kind"] == "gigapath_attn":
        # Supervised embedding: one table per (seed, fold), trained only on that fold's train patients.
        if seed is None or fold is None:
            raise ValueError(f"{name}: seed and fold are required")
        path = BASEDIR / "data" / spec["dir"] / f"seed{seed}_fold{fold}.embeddings.tsv"
        return pd.read_csv(path, sep="\t", index_col=0)
    if spec["kind"] == "gigapath":
        path = BASEDIR / "data" / spec["file"]
        raw = pd.read_parquet(path, columns=["filename", "embedding"])
        # filename has 2,808 exact-duplicate rows (upstream data artifact); drop them.
        raw = raw.drop_duplicates(subset="filename", keep="first")
        emb = np.stack(raw["embedding"].apply(lambda layers: np.asarray(layers)[-1]).to_numpy())
        return pd.DataFrame(emb, index=raw["filename"].to_numpy())
    raise ValueError(f"Unknown modality {name!r}")


def gigapath_slide_to_patient():
    """Series indexed by GigaPath slide `filename`, valued by patient barcode."""
    path = BASEDIR / "data" / MODALITY_SPECS["gigapath"]["file"]
    raw = pd.read_parquet(path, columns=["filename", "_PATIENT"])
    raw = raw.drop_duplicates(subset="filename", keep="first")
    return pd.Series(raw["_PATIENT"].to_numpy(), index=raw["filename"].to_numpy(), name="patient")


def expand_to_slides(patient_index, slide_to_patient):
    """All slide IDs belonging to any patient in patient_index."""
    mask = slide_to_patient.isin(patient_index)
    return pd.Index(slide_to_patient.index[mask])


def broadcast_to_slides(patient_indexed, slide_ids, slide_to_patient):
    """Reindex a patient-indexed Series/DataFrame to one row per slide."""
    patients = slide_to_patient.loc[slide_ids]
    out = patient_indexed.loc[patients.to_numpy()].copy()
    out.index = pd.Index(slide_ids)
    return out


def pad_to_match(a, b):
    """Zero-pad the lower-dim side of two same-row-count arrays up to the
    higher dim. No-op if dims already match."""
    da, db = a.shape[1], b.shape[1]
    if da == db:
        return a, b
    if da < db:
        a = np.pad(a, ((0, 0), (0, db - da)))
    else:
        b = np.pad(b, ((0, 0), (0, da - db)))
    return a, b


def build_master_folds(tcga_types, tissue_map, master_cohort, seeds, n_splits=3):
    """Tissue-stratified train/test patient membership, computed once per
    seed on the master cohort so every pair reuses the same fold membership.
    Returns {seed: {tissue: [(train_patient_index, test_patient_index), ...]}}"""
    covered = master_cohort.intersection(tcga_types.index)
    if len(covered) != len(master_cohort):
        print(f"[warn] build_master_folds: {len(master_cohort) - len(covered)} "
              f"master-cohort patients have no tcgaTypes label, dropped")
    tissue_map = tissue_map.loc[covered]
    tcga_types = tcga_types.loc[covered]
    tissues = tissue_map.unique()

    folds = {}
    for seed in seeds:
        folds[seed] = {}
        for t in tissues:
            curSet = tissue_map[tissue_map == t].index
            kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds[seed][t] = [
                (curSet[train_pos], curSet[test_pos])
                for train_pos, test_pos in kf.split(curSet, tcga_types[curSet])]
    return folds


def folds_for_pair(master_folds, seed, tissues, tissue_map, slide_to_patient=None):
    """Turn master per-seed patient-ID fold membership into the positional
    (train_pos, test_pos) tuples common.sample_train_transfer_common_pc
    expects, for one pair's sample space (tissue_map is already scoped to
    that pair). If slide_to_patient is given, membership is expanded to
    slide IDs first so a patient's slides land on the same side."""
    folds_by_tissue = {}
    for t in tissues:
        curSet = tissue_map[tissue_map == t].index
        pair_folds = []
        for train_patients, test_patients in master_folds.get(seed, {}).get(t, []):
            if slide_to_patient is not None:
                train_ids = expand_to_slides(train_patients, slide_to_patient)
                test_ids = expand_to_slides(test_patients, slide_to_patient)
            else:
                train_ids, test_ids = train_patients, test_patients
            train_ids = curSet.intersection(train_ids)
            test_ids = curSet.intersection(test_ids)
            pair_folds.append((curSet.get_indexer(train_ids), curSet.get_indexer(test_ids)))
        folds_by_tissue[t] = pair_folds
    return folds_by_tissue


def results_to_df(all_results, source, target, source_dim, target_dim, padded, condition):
    """Flatten common.train_rfs_calc_ba's {seed: {tissue: [fold_dict]}}
    output into one tidy row per (seed, tissue, fold), tagged with this
    pair's metadata. Mirrors common.json_to_df's per-class flattening."""
    rows = []
    for seed, tissues in all_results.items():
        for tissue, folds in tissues.items():
            for fold_i, fold in enumerate(folds):
                row = {
                    "source": source, "target": target,
                    "source_dim": source_dim, "target_dim": target_dim,
                    "padded": padded, "condition": condition,
                    "seed": int(seed), "tissue": tissue, "fold": fold_i,
                    "test_balanced": fold.get("test_balanced"),
                    "test_f1": fold.get("test_f1"),
                    "train_balanced": fold.get("train_balanced"),
                    "train_f1": fold.get("train_f1"),
                    "full_balanced": fold.get("full_balanced"),
                    "full_f1": fold.get("full_f1"),
                    "transfer_test_balanced": fold.get("transfer_test_balanced"),
                    "transfer_test_f1": fold.get("transfer_test_f1"),
                    "transfer_train_balanced": fold.get("transfer_train_balanced"),
                    "transfer_train_f1": fold.get("transfer_train_f1")}
                for metric in ["test_per_class", "train_per_class", "transfer_test_per_class", "transfer_train_per_class"]:
                    for tissue_label, tissue_metrics in fold.get(metric, {}).items():
                        row[f"{metric}_{tissue_label}_recall"] = tissue_metrics.get("recall")
                        row[f"{metric}_{tissue_label}_f1"] = tissue_metrics.get("f1")
                rows.append(row)
    return pd.DataFrame(rows)

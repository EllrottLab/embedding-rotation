#!/usr/bin/env python

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusion_core as fc  # noqa: E402


def get_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, choices=fc.SEEDS,
                        help="Anchor/split seed for this task.")
    parser.add_argument("--inputs-dir", required=True,
                        help="Directory built by prepare_inputs.py: the three "
                             "{modality}_embeddings.512.npz, sample_manifest.tsv, "
                             "input_manifest.json and a .complete marker.")
    parser.add_argument("--rotations", default=None,
                        help="Path to rotations.512.npz "
                             "(default: rotations.512.npz inside --inputs-dir).")
    parser.add_argument("--output-dir", required=True, help="Where seed_<seed>.tsv is written.")
    parser.add_argument("--cancers", nargs="+", default=None,
                        help="Restrict to these cancers (default: all in the manifest).")
    parser.add_argument("--n-estimators", type=int, default=100,
                        help="Trees per random forest (default: 100).")
    parser.add_argument("--rf-jobs", type=int, default=1,
                        help="Parallel workers per random forest (default: 1, for determinism).")
    parser.add_argument("--skip-hash-check", action="store_true",
                        help="Skip re-hashing the inputs against input_manifest.json.")
    args = parser.parse_args()
    if args.rotations is None:
        args.rotations = str(Path(args.inputs_dir) / "rotations.512.npz")
    return args


def evaluate_fold(manifest, embeddings, variants, tissue, seed, fold, n_estimators, rf_jobs):
    """Return the fusion + native rows for one (cancer, fold)."""
    positions = np.flatnonzero(manifest.tissue.to_numpy() == tissue)
    labels_all = manifest.subtype.to_numpy()[positions]
    train_local, test_local = fc.stratified_splits(labels_all, fc.N_FOLDS, seed)[fold]
    train_idx, test_idx = positions[train_local], positions[test_local]
    y_train = labels_all[train_local].astype(str)
    y_test = labels_all[test_local].astype(str)
    classes = np.sort(np.unique(labels_all)).astype(str)

    rna = embeddings["rna"]
    variant_trains, variant_tests = {}, {}
    for (modality, variant), array in variants.items():
        key = f"{modality}_{variant}"
        variant_trains[key] = array[train_idx]
        variant_tests[key] = array[test_idx]

    bundle = fc.build_transfer_bundle(
        rna[train_idx], rna[test_idx], variant_trains, variant_tests,
        y_train, classes, seed, fold, n_estimators, rf_jobs,
    )

    shared = {
        "tissue": tissue, "seed": seed, "fold": fold,
        "n_train": len(train_idx), "n_test": len(test_idx), "n_classes": len(classes),
    }
    rows = []

    def emit(analysis, combination, space, fusion, prediction):
        rows.append({
            "analysis": analysis, **shared,
            "combination": combination, "space": space, "fusion": fusion,
            "probability_mode": "raw", "control": "real",
            **fc.metrics(y_test, prediction),
        })

    # RNA alone: the frozen classifier's own argmax -- the floor everything else must beat.
    rna_argmax = classes[bundle["rna_test"].argmax(axis=1)]
    emit("fusion", "rna", "reference", "single", rna_argmax)

    # RNA-only stacker: pure recalibration, no auxiliary modality involved.
    rna_only = fc.fit_stacker(
        [bundle["rna_oof"]], [bundle["rna_test"]], y_train,
        fc.stacker_seed(seed, fold, "rna", "rna_only"),
    ).astype(str)
    emit("fusion", "rna", "reference", "stacked_lr", rna_only)

    # Auxiliary fusion, before and after rotation.
    for combination, modalities in fc.COMBINATIONS.items():
        for variant in fc.VARIANTS:
            oof, test = [], []
            for modality in modalities:
                if modality == "rna":
                    oof.append(bundle["rna_oof"])
                    test.append(bundle["rna_test"])
                else:
                    key = f"{modality}_{variant}"
                    oof.append(bundle["variant_oof"][key])
                    test.append(bundle["variant_test"][key])
            stacked = fc.fit_stacker(
                oof, test, y_train, fc.stacker_seed(seed, fold, combination, variant),
            ).astype(str)
            emit("fusion", combination, variant, "stacked_lr", stacked)

    # Native per-modality baselines.  RNA's native model IS the frozen outer classifier, so it
    # is reused rather than refit; RPPA and methylation each get their own forest.
    emit("native", "rna", "native", "single", rna_argmax)
    for modality in fc.SOURCE_MODALITIES:
        classifier = fc.make_rf(
            n_estimators, fc.outer_rf_seed(seed, fold, fc.BASE_OFFSET[modality]), rf_jobs,
        )
        source = embeddings[modality]
        classifier.fit(source[train_idx], y_train)
        emit("native", modality, "native", "single", classifier.predict(source[test_idx]))

    return rows


def main():
    args = get_args()
    started = time.time()
    print(f"[load] inputs_dir={args.inputs_dir}", flush=True)
    manifest, embeddings, rotation_path, rotation_diagnostics = fc.load_inputs(
        args.inputs_dir, args.rotations, verify_hashes=not args.skip_hash_check,
    )
    print(f"[load] rotations={rotation_path}", flush=True)
    print(rotation_diagnostics[rotation_diagnostics.seed == args.seed].to_string(index=False),
          flush=True)

    variants = fc.build_source_variants(embeddings, rotation_path, args.seed)
    tissues = sorted(args.cancers or manifest.tissue.unique().tolist())
    print(f"[run] seed={args.seed} cancers={len(tissues)}", flush=True)

    rows = []
    for index, tissue in enumerate(tissues, start=1):
        tissue_started = time.time()
        for fold in range(fc.N_FOLDS):
            rows.extend(evaluate_fold(
                manifest, embeddings, variants, tissue, args.seed, fold,
                args.n_estimators, args.rf_jobs,
            ))
        print(f"[{index:2d}/{len(tissues)}] {tissue:10s} "
              f"{time.time() - tissue_started:6.1f}s", flush=True)

    frame = pd.DataFrame(rows)
    output = Path(args.output_dir) / f"seed_{args.seed}.tsv"
    fc.atomic_tsv(frame, output)
    print(f"\n[done] {len(frame)} rows -> {output}  ({time.time() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

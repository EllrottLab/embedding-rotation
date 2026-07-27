#!/usr/bin/env python

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

SEEDS = (42, 123, 456, 789, 101112)
MODALITIES = ("rna", "rppa", "meth")
SOURCE_MODALITIES = ("rppa", "meth")
VARIANTS = ("unrotated", "rotated")
COMBINATIONS = {
    "rna+rppa": ("rna", "rppa"),
    "rna+meth": ("rna", "meth"),
    "rna+rppa+meth": ("rna", "rppa", "meth"),
}

DIM = 512
N_FOLDS = 3

# Seed-stream offsets.  Every classifier gets its own deterministic stream so that, for a given
# seed and fold, results are reproducible run to run.  RNA uses offset 0.
BASE_OFFSET = {"rna": 0, "rppa": 3, "meth": 4}
RNA_OFFSET = BASE_OFFSET["rna"]
COMBO_OFFSET = {"rna": 9, "rna+rppa": 6, "rna+meth": 7, "rna+rppa+meth": 8}
VARIANT_STACKER_OFFSET = {"unrotated": 0, "rotated": 1, "rna_only": 11}
MODE_BIT = {"raw": 0}


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_tsv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


# --------------------------------------------------------------------------- #
# Rotation
# --------------------------------------------------------------------------- #
def apply_scaled_rotation(array, rotation, scale):
    """The researcher's transform: rotate into RNA space, then scale per target coordinate."""
    return (np.asarray(array) @ np.asarray(rotation) * np.asarray(scale)).astype("float32")


def validate_rotation_bundle(path, seeds=SEEDS, dim=DIM):
    """Structural validation of the rotation archive; returns a per-(seed, modality) frame.

    Checks the properties that actually matter -- keys present, right shape, finite, and a
    proper rotation (orthogonal with determinant +1).  A wrong or corrupted archive fails
    here regardless of where it came from.
    """
    path = Path(path).resolve()
    diagnostics = []
    with np.load(path) as archive:
        expected = {
            f"{seed}_{modality}_rna_{kind}"
            for seed in seeds for modality in SOURCE_MODALITIES for kind in ("R", "k")
        }
        missing = expected.difference(archive.files)
        if missing:
            raise ValueError(f"Rotation bundle missing keys: {sorted(missing)}")
        for seed in seeds:
            for modality in SOURCE_MODALITIES:
                rotation = archive[f"{seed}_{modality}_rna_R"]
                scale = archive[f"{seed}_{modality}_rna_k"]
                if rotation.shape != (dim, dim) or scale.shape != (dim,):
                    raise ValueError(f"Bad rotation shape for {seed} {modality}")
                if not np.isfinite(rotation).all() or not np.isfinite(scale).all():
                    raise ValueError(f"Non-finite rotation for {seed} {modality}")
                orth_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(dim))))
                determinant = float(np.linalg.det(rotation))
                if orth_error > 1e-4 or determinant < 0.99:
                    raise ValueError(
                        f"Rotation for {seed} {modality} is not a proper rotation "
                        f"(orthogonality error {orth_error:.2e}, det {determinant:.4f})"
                    )
                diagnostics.append({
                    "seed": seed, "modality": modality, "determinant": determinant,
                    "orthogonality_max_error": orth_error,
                    "scale_min": float(scale.min()), "scale_max": float(scale.max()),
                })
    return path, pd.DataFrame(diagnostics)


def verify_against_input_manifest(inputs_dir):
    """Re-hash the artifacts and compare with the digests recorded when they were built.

    This catches a truncated or half-rewritten file.  The digests are produced locally by
    prepare_inputs.py, so this stays meaningful no matter who generated the inputs.
    """
    manifest_path = Path(inputs_dir) / "input_manifest.json"
    if not manifest_path.exists():
        return None
    recorded = json.loads(manifest_path.read_text())
    mismatched = [name for name, digest in recorded.get("sha256", {}).items()
                  if sha256_file(Path(inputs_dir) / name) != digest]
    if mismatched:
        raise ValueError(
            f"Input artifacts changed since they were built: {sorted(mismatched)}. "
            "Rebuild them with prepare_inputs.py."
        )
    return recorded


def load_inputs(inputs_dir, rotations, verify_hashes=True):
    """Load the embeddings + patient manifest and validate them against each other."""
    inputs_dir = Path(inputs_dir).resolve()
    if not (inputs_dir / ".complete").exists():
        raise FileNotFoundError(
            f"No .complete marker in {inputs_dir}; run prepare_inputs.py first."
        )
    if verify_hashes:
        verify_against_input_manifest(inputs_dir)
    rotation_path, rotation_diagnostics = validate_rotation_bundle(rotations)
    manifest = pd.read_csv(inputs_dir / "sample_manifest.tsv", sep="\t", dtype=str)
    if not manifest.patient_id.is_unique:
        raise ValueError("sample_manifest.tsv contains duplicate patient_id values")
    n_patients = len(manifest)

    embeddings = {}
    for modality in MODALITIES:
        path = inputs_dir / f"{modality}_embeddings.512.npz"
        with np.load(path) as archive:
            patient_ids = archive["patient_id"].astype(str)
            embedding = archive["embedding"].astype("float32")
        if not np.array_equal(patient_ids, manifest.patient_id.to_numpy()):
            raise ValueError(f"{modality} patient order does not match the manifest")
        if embedding.shape != (n_patients, DIM) or not np.isfinite(embedding).all():
            raise ValueError(
                f"Invalid {modality} embeddings: shape {embedding.shape}, "
                f"expected ({n_patients}, {DIM})")
        embeddings[modality] = embedding
    return manifest, embeddings, rotation_path, rotation_diagnostics


def build_source_variants(embeddings, rotations_path, seed):
    """``variants[(modality, variant)] -> (n_patients, dim)`` for the two real variants.

    ``unrotated`` is the source modality in its own coordinates -- the control that shows what
    the frozen RNA classifier makes of an unaligned space.  ``rotated`` is the same embedding
    mapped into RNA space.  No synthetic controls are built, so no rotation is ever refit and
    ``embkit`` is not required.
    """
    variants = {}
    with np.load(Path(rotations_path)) as archive:
        for modality in SOURCE_MODALITIES:
            source = embeddings[modality]
            rotation = archive[f"{seed}_{modality}_rna_R"].astype("float32")
            scale = archive[f"{seed}_{modality}_rna_k"].astype("float32")
            variants[(modality, "unrotated")] = source
            variants[(modality, "rotated")] = apply_scaled_rotation(source, rotation, scale)
    return variants


# --------------------------------------------------------------------------- #
# Splits, seeding, classifiers
# --------------------------------------------------------------------------- #
def adaptive_inner_splits(labels):
    minimum = int(pd.Series(labels).value_counts().min())
    if minimum < 2:
        raise ValueError(f"Outer training class support {minimum} cannot support cross-fitting")
    return min(3, minimum)


def stratified_splits(labels, n_splits, seed):
    labels = np.asarray(labels)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return list(splitter.split(np.zeros(len(labels)), labels))


def outer_rf_seed(seed, fold, offset):
    return int(seed * 1000 + fold * 10 + offset)


def sklearn_seed(value):
    """Map deterministic seed streams into sklearn's unsigned 32-bit range."""
    return int(int(value) % (2**32 - 1))


def stacker_seed(seed, fold, combination, variant):
    """Distinct seed per stacker, for provenance (lbfgs itself is deterministic)."""
    return int(
        seed * 1000
        + fold * 10
        + COMBO_OFFSET[combination] * 13
        + VARIANT_STACKER_OFFSET[variant] * 3
        + MODE_BIT["raw"]
    )


def make_rf(n_estimators, random_state, rf_jobs):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=int(random_state),
        n_jobs=rf_jobs,
    )


def align_probabilities(probabilities, model_classes, classes):
    """Re-index a classifier's ``predict_proba`` onto the tissue's full class list."""
    output = np.zeros((len(probabilities), len(classes)), dtype=float)
    positions = {str(value): index for index, value in enumerate(classes)}
    for source_index, label in enumerate(model_classes):
        output[:, positions[str(label)]] = probabilities[:, source_index]
    return output


# --------------------------------------------------------------------------- #
# The frozen-RNA transfer bundle
# --------------------------------------------------------------------------- #
def build_transfer_bundle(rna_train, rna_test, variant_trains, variant_tests, y_train,
                          classes, seed, fold, n_estimators, rf_jobs):
    """Train one RNA classifier (inner CV + outer) and score RNA *and* every source variant.

    The same inner classifiers score the source variants' validation rows, giving the stacker
    leakage-safe out-of-fold probabilities; the same outer classifier scores the variants' test
    rows.  The source modality is only ever an input to ``predict_proba`` -- never to ``fit`` --
    which is the whole point of the probe.
    """
    offset = RNA_OFFSET
    splits = adaptive_inner_splits(y_train)
    inner_seed = int(seed * 1009 + fold * 37 + offset * 11)

    rna_oof = np.empty((len(y_train), len(classes)), dtype=float)
    variant_oof = {key: np.empty((len(y_train), len(classes)), dtype=float)
                   for key in variant_trains}

    for inner_fold, (train, validation) in enumerate(
        stratified_splits(y_train, splits, inner_seed)
    ):
        classifier = make_rf(
            n_estimators,
            sklearn_seed(seed * 100000 + fold * 1000 + offset * 10 + inner_fold),
            rf_jobs,
        )
        classifier.fit(rna_train[train], y_train[train])
        rna_oof[validation] = align_probabilities(
            classifier.predict_proba(rna_train[validation]), classifier.classes_, classes
        )
        for key, array in variant_trains.items():
            variant_oof[key][validation] = align_probabilities(
                classifier.predict_proba(array[validation]), classifier.classes_, classes
            )

    outer = make_rf(n_estimators, outer_rf_seed(seed, fold, offset), rf_jobs)
    outer.fit(rna_train, y_train)
    rna_test_probabilities = align_probabilities(
        outer.predict_proba(rna_test), outer.classes_, classes
    )
    variant_test = {
        key: align_probabilities(outer.predict_proba(array), outer.classes_, classes)
        for key, array in variant_tests.items()
    }
    return {
        "rna_oof": rna_oof,
        "rna_test": rna_test_probabilities,
        "variant_oof": variant_oof,
        "variant_test": variant_test,
        "inner_splits": splits,
    }


def fit_stacker(oof_probabilities, test_probabilities, labels, seed):
    """Logistic stacker over horizontally concatenated per-modality probability matrices."""
    train = np.concatenate(oof_probabilities, axis=1)
    test = np.concatenate(test_probabilities, axis=1)
    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", solver="lbfgs", max_iter=5000,
        random_state=int(seed),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(train, labels)
    return classifier.predict(test)


def metrics(y_true, prediction):
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted")),
    }

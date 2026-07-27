#!/usr/bin/env python

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusion_data as fd  # noqa: E402


def get_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True,
                        help="Directory holding " + ", ".join(sorted(fd.DATA_FILES.values())))
    parser.add_argument("--models-dir", required=True,
                        help="Directory holding " + ", ".join(sorted(fd.MODEL_FILES.values())))
    parser.add_argument("--output-dir", required=True, help="Where the artifacts are written.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(fd.SEEDS),
                        help="Seeds to fit rotations for (default: %(default)s).")
    parser.add_argument("--anchors", type=int, default=fd.N_ANCHORS,
                        help="Anchor patients per rotation (default: %(default)s).")
    return parser.parse_args()


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def fit_rotations(embeddings, seeds, anchors):
    """Fit the scaled rotation mapping each source modality into RNA space, per seed.

    The anchor draw is deliberately exact: seed the global NumPy RNG, then take
    ``np.random.choice(n_patients, anchors, replace=False)`` as the FIRST draw from that
    stream.  Anchors are drawn from the whole cohort, so they overlap patients that later
    appear in evaluation test folds -- a known limitation, preserved here on purpose so the
    rotations match the ones the analysis was built on.
    """
    from embkit.align import procrustes_scale

    rna = embeddings["rna"]
    arrays, diagnostics = {}, []
    for seed in seeds:
        np.random.seed(int(seed))
        anchor_positions = np.random.choice(len(rna), anchors, replace=False)
        rna_anchor = rna[anchor_positions]
        for modality in fd.SOURCE_MODALITIES:
            rotation, scale = procrustes_scale(embeddings[modality][anchor_positions], rna_anchor)
            rotation = np.asarray(rotation)
            arrays[f"{seed}_{modality}_rna_R"] = rotation.astype("float32")
            arrays[f"{seed}_{modality}_rna_k"] = np.asarray(scale).astype("float32")
            diagnostics.append({
                "seed": int(seed),
                "modality": modality,
                "determinant": float(np.linalg.det(rotation)),
                "orthogonality_max_error": float(
                    np.max(np.abs(rotation.T @ rotation - np.eye(rotation.shape[0])))),
                "scale_min": float(np.min(scale)),
                "scale_max": float(np.max(scale)),
            })
        print(f"[rot ] seed {seed}: {anchors} anchors, "
              f"{len(fd.SOURCE_MODALITIES)} rotations", flush=True)
    return arrays, pd.DataFrame(diagnostics)


def main():
    args = get_args()
    started = time.time()
    data_dir, models_dir = Path(args.data_dir), Path(args.models_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fd.check_inputs(data_dir, models_dir)

    complete_marker = output / ".complete"
    if complete_marker.exists():
        complete_marker.unlink()          # never leave a stale marker over a partial rebuild

    frames, patients, labels, tissue = fd.load_cohort(data_dir)

    embeddings, device = {}, None
    for index, modality in enumerate(fd.MODALITIES):
        frame = frames[modality]
        print(f"[enc ] {modality}: {frame.shape}", flush=True)
        embeddings[modality], device = fd.encode_frame(
            models_dir / fd.MODEL_FILES[modality], frame, device, report_slot=(index == 0),
        )
        expected = (len(patients), fd.LATENT_DIM)
        if embeddings[modality].shape != expected:
            raise ValueError(
                f"{modality} embedding shape {embeddings[modality].shape} != {expected}")
        atomic_npz(output / f"{modality}_embeddings.512.npz",
                   patient_id=patients.to_numpy(dtype=str),
                   embedding=embeddings[modality])
        frames[modality] = None           # the raw matrices are large; release as we go
        gc.collect()
    print(f"[enc ] device: {device}", flush=True)

    manifest = pd.DataFrame({
        "patient_id": patients,
        "tissue": tissue.to_numpy(),
        "subtype": labels.to_numpy(),
    })
    manifest_path = output / "sample_manifest.tsv"
    atomic_write(manifest_path, manifest.to_csv(sep="\t", index=False))

    rotations, diagnostics = fit_rotations(embeddings, args.seeds, args.anchors)
    atomic_npz(output / "rotations.512.npz", **rotations)
    print("\n" + diagnostics.to_string(index=False), flush=True)

    artifacts = ["sample_manifest.tsv", "rotations.512.npz"] + [
        f"{modality}_embeddings.512.npz" for modality in fd.MODALITIES]
    atomic_write(output / "input_manifest.json", json.dumps({
        "n_patients": int(len(patients)),
        "n_cancers": int(tissue.nunique()),
        "latent_dim": fd.LATENT_DIM,
        "seeds": [int(s) for s in args.seeds],
        "anchors": int(args.anchors),
        "device": device,
        "sha256": {name: sha256_file(output / name) for name in sorted(artifacts)},
    }, indent=2) + "\n")

    complete_marker.touch()
    print(f"\n[done] inputs in {output}  ({time.time() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

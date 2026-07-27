#!/usr/bin/env python

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

# Version-stable across every embkit release; only the encode() wrapper differs.
from embkit.preprocessing import ExpMinMaxScaler, MinMaxScaler, get_dataset_nonzero_mask
from embkit.files import H5Reader

MODALITIES = ("rna", "rppa", "meth")
SOURCE_MODALITIES = ("rppa", "meth")
LATENT_DIM = 512
N_ANCHORS = 400
SEEDS = (42, 123, 456, 789, 101112)

# Raw inputs expected under --data-dir.
DATA_FILES = {
    "rna": "tcga.tumor.hugo.tsv",
    "labels": "gdan_labels.tsv",
    "rppa": "rppa.tsv",
    "meth": "tcga_HM450.hdf5",
}
MODEL_FILES = {
    "rna": f"tcga.rna_tumor.{LATENT_DIM}.model",
    "rppa": f"tcga.rppa_tumor.{LATENT_DIM}.model",
    "meth": f"tcga.hm450_tumor.{LATENT_DIM}.model",
}
METH_GROUP = "hm450"
METH_ZERO_FRACTION = 0.05
BARCODE_LEN = 12          # TCGA patient barcode prefix


def check_inputs(data_dir, models_dir):
    """Fail early, with the full list of what is missing rather than one file at a time."""
    missing = [str(Path(data_dir) / name) for name in DATA_FILES.values()
               if not (Path(data_dir) / name).exists()]
    missing += [str(Path(models_dir) / name) for name in MODEL_FILES.values()
                if not (Path(models_dir) / name).exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n  " + "\n  ".join(missing))


# --------------------------------------------------------------------------- #
# Raw matrices
# --------------------------------------------------------------------------- #
def _to_patient_index(frame, deduplicate=True):
    frame = frame.rename(index=lambda x: x[:BARCODE_LEN])
    if deduplicate:
        frame = frame.loc[~frame.index.duplicated(keep="first")]
    return frame


def load_labels(data_dir):
    """Subtype label per patient, e.g. ``BRCA_1``.  Tissue is the prefix before the underscore."""
    return pd.read_csv(Path(data_dir) / DATA_FILES["labels"], sep="\t", index_col=0,
                       header=None, names=["type"])["type"]


def load_rna(data_dir):
    frame = pd.read_csv(Path(data_dir) / DATA_FILES["rna"], sep="\t", index_col=0)
    frame = _to_patient_index(frame)
    scaler = ExpMinMaxScaler()          # min-max over log2(x + 1)
    scaler.fit(frame)
    return pd.DataFrame(scaler.transform(frame), index=frame.index, columns=frame.columns)


def load_rppa(data_dir):
    frame = pd.read_csv(Path(data_dir) / DATA_FILES["rppa"], sep="\t", index_col=0)
    # Truncated to the patient barcode but deliberately NOT de-duplicated, unlike RNA and
    # methylation.  The asymmetry is intentional -- it matches the preprocessing these encoders
    # and every published number were produced with.  load_cohort() asserts the row count, so a
    # duplicate appearing here would be caught rather than silently inflating the cohort.
    frame = _to_patient_index(frame, deduplicate=False)
    scaler = MinMaxScaler()
    scaler.fit(frame)
    return pd.DataFrame(scaler.transform(frame), index=frame.index, columns=frame.columns)


def load_meth(data_dir):
    """Read the HM450 matrix and keep probes whose zero fraction is below the threshold.

    This materialises the whole matrix in memory and is what drives the job's RAM request.
    """
    reader = H5Reader(str(Path(data_dir) / DATA_FILES["meth"]), METH_GROUP)
    mask = get_dataset_nonzero_mask(reader, METH_ZERO_FRACTION)
    frame = pd.DataFrame(
        np.squeeze(np.array(reader[:]))[:, mask[0]].astype("float32"),
        index=reader.index,
        columns=reader.columns[mask[0]],
    )
    return _to_patient_index(frame)


def load_cohort(data_dir):
    """Complete-case cohort shared by all three modalities.

    The intersection order (labels -> RNA -> methylation -> RPPA) is load-bearing: it fixes
    both the membership and the row order that every embedding and rotation inherits.
    """
    labels = load_labels(data_dir)

    print("[data] RNA", flush=True)
    rna = load_rna(data_dir)
    shared = labels.index.intersection(rna.index)
    labels = labels[shared]

    print("[data] methylation", flush=True)
    meth = load_meth(data_dir)
    shared = labels.index.intersection(meth.index)
    labels = labels[shared]

    print("[data] RPPA", flush=True)
    rppa = load_rppa(data_dir)
    shared = labels.index.intersection(rppa.index)
    labels = labels[shared]

    tissue = labels.map(lambda x: x.split("_")[0])
    frames = {
        "rna": rna.loc[shared].astype("float32"),
        "rppa": rppa.loc[shared].astype("float32"),
        "meth": meth.loc[shared].astype("float32"),
    }
    # A duplicate patient barcode in any modality would make .loc[shared] return extra rows and
    # silently misalign every embedding against the manifest.  Catch it here instead.
    for modality, frame in frames.items():
        if len(frame) != len(shared):
            raise ValueError(
                f"{modality} has {len(frame)} rows for {len(shared)} patients -- duplicate "
                "barcodes in the source matrix"
            )
    print(f"[data] cohort: {len(shared)} patients, {tissue.nunique()} cancers", flush=True)
    return frames, shared, labels, tissue


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def encode_mu(model, tensor):
    """Latent mean of a batch.

    Reads slot 0 of ``Encoder.forward``, which is ``mu`` in every embkit release.  Do not
    replace this with ``model.encode()`` -- see the module docstring.
    """
    import torch

    with torch.no_grad():
        return model.encoder(tensor)[0]


def check_encoder_slot(model, tensor):
    """Compare encode_mu() against model.encode(); returns a human-readable verdict.

    Not an error either way: agreement means the installed embkit already returns the latent
    mean, disagreement means it returns the hidden activation and this module is correcting
    for it.  Silence would be the dangerous outcome, so the result is always printed.
    """
    import torch

    with torch.no_grad():
        mu = model.encoder(tensor)[0]
        try:
            wrapped = model.encode(tensor)
        except Exception as error:                                   # pragma: no cover
            return f"model.encode() raised {type(error).__name__}: {error}; using encoder slot 0"
    if wrapped.shape != mu.shape:
        return f"model.encode() shape {tuple(wrapped.shape)} != mu {tuple(mu.shape)}; using slot 0"
    if torch.allclose(wrapped, mu, atol=1e-6):
        return "model.encode() already returns the latent mean; encode_mu() agrees"
    delta = float((wrapped - mu).abs().max())
    return (f"model.encode() returns a DIFFERENT representation (max abs diff {delta:.4g}); "
            "encode_mu() is using the latent mean, which is the correct one")


def encode_frame(model_path, frame, device=None, report_slot=False):
    """Encode one modality's matrix to its latent means."""
    import torch
    from embkit import dataframe_tensor, factory, get_device
    import embkit.models.vae  # noqa: F401  -- registers the model classes for factory.load

    if device is None:
        device = get_device()
    dtype = torch.float32
    model = factory.load(str(model_path), device=device, dtype=dtype)
    model.to(device)
    model.eval()
    if hasattr(model, "_sampling"):
        model._sampling = False          # deterministic latents; eval() alone is not enough
    tensor = dataframe_tensor(frame, device=device, dtype=dtype)
    if report_slot:
        print(f"[encoder] {check_encoder_slot(model, tensor[:8])}", flush=True)
    embedding = encode_mu(model, tensor).detach().cpu().numpy().astype("float32")

    del tensor, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return embedding, str(device)

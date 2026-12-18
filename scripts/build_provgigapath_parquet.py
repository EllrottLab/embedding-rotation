#!/usr/bin/env python
# Builds data/provgigapath_embeddings_with_metadata.parquet from the Waldron Lab
# slide-level Prov-GigaPath features joined to the Xena TCGA survival table.

import argparse
import gzip
import io
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

BASEDIR = os.path.dirname(os.path.abspath(__file__))
BUCKET = "https://nyu1.osn.mghpcc.org/waldronlab-image-features"
PREFIX = "provgigapath/slide_level/"
XENA_SURVIVAL = "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp"
EMBED_COLUMNS = [f"layer_{i}_embed" for i in range(13)] + ["last_layer_embed"]
FLOAT_PATTERN = re.compile(r"-?\d+\.\d+e[+-]\d+|-?\d+\.\d+|-?\binf\b|\bnan\b")
EMBED_DIM = 768


def curl(url, max_time=120):
    """Fetch a URL into memory, raising on any HTTP or transport error."""
    result = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--max-time", str(max_time), url],
                            capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"curl failed for {url}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def list_slide_keys():
    """Object keys under the slide-level prefix.

    Returns
    -------
    list of str
        S3 keys, one per slide.
    """
    keys, token = [], None
    while True:
        url = f"{BUCKET}?list-type=2&prefix={PREFIX}&max-keys=1000"
        if token:
            from urllib.parse import quote
            url += "&continuation-token=" + quote(token, safe="")
        xml = curl(url).decode()
        page = re.findall(r"<Key>([^<]+)</Key>", xml)
        keys.extend(k for k in page if k.endswith(".csv.gz"))
        match = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not match or not page:
            return keys
        token = match.group(1)


def parse_layers(row):
    """Pull the 14 per-layer vectors out of one slide's stringified tensors.

    Parameters
    ----------
    row : pandas.Series
        One row of a slide-level CSV, holding tensor reprs in EMBED_COLUMNS.

    Returns
    -------
    list of numpy.ndarray
        14 arrays of 768 float64 values.
    """
    layers = []
    for column in EMBED_COLUMNS:
        values = FLOAT_PATTERN.findall(str(row[column]))
        if len(values) != EMBED_DIM:
            raise ValueError(f"{column}: parsed {len(values)} floats, expected {EMBED_DIM}")
        layers.append(np.asarray(values, dtype=np.float64))
    return layers


def fetch_slide(key):
    """Download and parse one slide-level object into (filename, embedding)."""
    raw = curl(f"{BUCKET}/{key}")
    with gzip.open(io.BytesIO(raw), "rt") as handle:
        frame = pd.read_csv(handle)
    row = frame.iloc[0]
    filename = os.path.splitext(str(row["slide_name"]))[0] + ".h5"
    return filename, parse_layers(row)


def get_args():
    parser = argparse.ArgumentParser(description="Build the Prov-GigaPath slide embedding parquet from the Waldron Lab bucket and Xena survival table.")
    parser.add_argument("-o", "--outfile", default=os.path.join(BASEDIR, "..", "data", "provgigapath_embeddings_with_metadata.parquet"),
                        help="Output parquet path.")
    parser.add_argument("-w", "--workers", type=int, default=16, help="Parallel downloads (default: 16).")
    parser.add_argument("--limit", type=int, default=None, help="Only fetch this many slides, for smoke tests.")
    return parser.parse_args()


def main():
    args = get_args()

    keys = list_slide_keys()
    if args.limit:
        keys = keys[:args.limit]
    print(f"{len(keys)} slide-level objects")

    records, errors = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_slide, key): key for key in keys}
        for future in tqdm(as_completed(futures), total=len(futures), desc="fetching slides"):
            try:
                records.append(future.result())
            except Exception as exc:
                print(f"  [error] {futures[future]}: {exc}", file=sys.stderr)
                errors += 1
    if errors:
        raise SystemExit(f"{errors}/{len(keys)} slides failed")

    embeddings = pd.DataFrame({"filename": [f for f, _ in records],
                               "embedding": [e for _, e in records]})
    embeddings["_PATIENT"] = embeddings["filename"].str[:12]

    survival = pd.read_csv(io.BytesIO(curl(XENA_SURVIVAL)), sep="\t")
    print(f"survival table: {survival.shape[0]} rows, {survival.shape[1]} columns")

    joined = embeddings.merge(survival, on="_PATIENT", how="inner")
    joined = joined[["filename", "embedding", "_PATIENT"] + [c for c in survival.columns if c != "_PATIENT"]]

    os.makedirs(os.path.dirname(os.path.abspath(args.outfile)), exist_ok=True)
    joined.to_parquet(args.outfile, index=False, compression="zstd")
    print(f"wrote {len(joined)} rows ({joined['filename'].nunique()} slides) -> {args.outfile}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# Pulls per-tile GigaPath embeddings (1536-d) for the TCGA cases in a labels file.
# # from: nyu1.osn.mghpcc.org/waldronlab-image-features/provgigapath/tile_level/
# Each case barcode maps to potentially multiple WSIs; we list the bucket by
# barcode prefix, keep primary-tumor slides (sample type "01" by default),
# and save one .npz tile bag per slide.

import argparse
import csv
import io
import os
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_URL = "https://nyu1.osn.mghpcc.org"
BUCKET = "waldronlab-image-features"
PREFIX = "provgigapath/tile_level/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
META_COLS = ["slide_name", "tile_id", "tile_name", "tile_x", "tile_y"]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def curl_get(url, max_time=180):
    result = subprocess.run(
        ["curl", "-sS", "--fail", "--max-time", str(max_time), url],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"curl failed ({result.returncode}) for {url}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def list_slide_keys(case_barcode):
    keys = []
    prefix = PREFIX + case_barcode
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        xml_bytes = curl_get(f"{BASE_URL}/{BUCKET}/?{urlencode(params)}", max_time=30)
        root = ET.fromstring(xml_bytes)
        keys.extend(el.text for el in root.findall("s3:Contents/s3:Key", S3_NS))
        truncated = root.find("s3:IsTruncated", S3_NS)
        if truncated is None or truncated.text != "true":
            break
        token = root.find("s3:NextContinuationToken", S3_NS).text
    return keys


def sample_type_of(key):
    slide_name = os.path.basename(key).split(".", 1)[0]
    parts = slide_name.split("-")
    return parts[3][:2] if len(parts) > 3 else None


def fetch_and_save(key, case_barcode, subtype, out_dir, overwrite):
    slide_name = os.path.basename(key).split(".csv.gz")[0]
    out_path = os.path.join(out_dir, slide_name + ".npz")
    if os.path.exists(out_path) and not overwrite:
        n_tiles = int(np.load(out_path)["tile_id"].shape[0])
        return slide_name, "skipped", n_tiles, out_path

    content = curl_get(f"{BASE_URL}/{BUCKET}/{key}", max_time=180)
    buf = io.BytesIO(content)
    header_cols = pd.read_csv(buf, compression="gzip", nrows=0).columns
    embed_cols = [c for c in header_cols if c not in META_COLS]
    # Parse straight into float32/int32; the default float64 inference would
    # roughly double peak memory for slides with tens of thousands of tiles.
    # tile_id/tile_x/tile_y are left unconstrained: some files (upstream data
    # artifact) store tile_x/tile_y as "tensor(-316.)" instead of a plain
    # number, which a forced int32 dtype would fail to parse.
    dtype = {c: "float32" for c in embed_cols}
    buf.seek(0)
    df = pd.read_csv(buf, compression="gzip", dtype=dtype)

    def as_int32(col):
        return pd.to_numeric(col.astype(str).str.extract(r"(-?\d+\.?\d*)", expand=False)).to_numpy(dtype=np.int32)

    np.savez_compressed(
        out_path,
        embeddings=df[embed_cols].to_numpy(dtype=np.float32),
        tile_x=as_int32(df["tile_x"]),
        tile_y=as_int32(df["tile_y"]),
        tile_id=as_int32(df["tile_id"]),
        slide_name=slide_name,
        case_barcode=case_barcode,
        subtype=subtype,
    )
    return slide_name, "ok", len(df), out_path


def main():
    parser = argparse.ArgumentParser(description="Extract GigaPath tile-level embeddings for labeled TCGA cases.")
    parser.add_argument("--labels", default=os.path.join(REPO_ROOT, "data", "gdan_labels.tsv"),
                         help="TSV with columns: case_barcode, subtype (no header).")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data", "gigapath_tile_embeddings"))
    parser.add_argument("--sample-type", default="01", help="Keep only this sample type code (01=primary tumor). Use 'all' to keep every sample type.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N cases (for testing).")
    parser.add_argument("--list-workers", type=int, default=16, help="Threads for bucket listing (cheap, network-only).")
    parser.add_argument("--download-workers", type=int, default=4,
                         help="Threads for download+parse. Each in-flight slide can hold a "
                              "100MB+ DataFrame; keep this low relative to --mem.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only list matching slides and report counts; download nothing.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    labels = pd.read_csv(args.labels, sep="\t", header=None, names=["case_barcode", "subtype"])
    if args.limit:
        labels = labels.iloc[:args.limit]

    jobs = []
    no_slide_rows = []
    with ThreadPoolExecutor(max_workers=args.list_workers) as pool:
        futures = {
            pool.submit(list_slide_keys, case_barcode): (case_barcode, subtype)
            for case_barcode, subtype in labels.itertuples(index=False)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="listing bucket"):
            case_barcode, subtype = futures[future]
            keys = future.result()
            if args.sample_type != "all":
                keys = [k for k in keys if sample_type_of(k) == args.sample_type]
            if not keys:
                no_slide_rows.append([case_barcode, subtype, "", "no_slide", 0, ""])
            for key in keys:
                jobs.append((key, case_barcode, subtype))

    if args.dry_run:
        n_cases_matched = len({c for _, c, _ in jobs})
        print(f"{len(jobs)} slides across {n_cases_matched}/{len(labels)} cases would be fetched; "
              f"{len(no_slide_rows)} cases have no matching slide.")
        return

    n_errors = 0
    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case_barcode", "subtype", "slide_name", "status", "n_tiles", "out_path"])
        writer.writerows(no_slide_rows)

        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            futures = {
                pool.submit(fetch_and_save, key, case_barcode, subtype, args.out_dir, args.overwrite): (key, case_barcode, subtype)
                for key, case_barcode, subtype in jobs
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="fetching tiles"):
                key, case_barcode, subtype = futures[future]
                try:
                    slide_name, status, n_tiles, out_path = future.result()
                except Exception as exc:
                    slide_name = os.path.basename(key)
                    status, n_tiles, out_path = f"error: {exc}", 0, ""
                    n_errors += 1
                writer.writerow([case_barcode, subtype, slide_name, status, n_tiles, out_path])
                fh.flush()

    print(f"{len(jobs)} slides across {len(labels)} cases. Manifest: {manifest_path}")
    if n_errors:
        raise SystemExit(f"{n_errors}/{len(jobs)} slides failed; rerun to retry them")


if __name__ == "__main__":
    main()

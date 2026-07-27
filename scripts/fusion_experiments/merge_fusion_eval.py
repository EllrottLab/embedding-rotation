#!/usr/bin/env python

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusion_core as fc  # noqa: E402

HEADLINE = [
    ("rna", "reference", "single"),
    ("rna", "reference", "stacked_lr"),
    ("rna+meth", "unrotated", "stacked_lr"),
    ("rna+meth", "rotated", "stacked_lr"),
    ("rna+rppa", "unrotated", "stacked_lr"),
    ("rna+rppa", "rotated", "stacked_lr"),
    ("rna+rppa+meth", "unrotated", "stacked_lr"),
    ("rna+rppa+meth", "rotated", "stacked_lr"),
]


def get_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-dir", required=True, help="Directory of seed_*.tsv files.")
    parser.add_argument("--output-dir", required=True, help="Where the merged tables go.")
    parser.add_argument("--expect-seeds", type=int, default=len(fc.SEEDS),
                        help=f"Fail unless this many seeds are present (default: {len(fc.SEEDS)}).")
    parser.add_argument("--rna-anchor", type=float, default=None,
                        help="Optional reference value for the RNA-alone macro balanced "
                             "accuracy. When given, the run fails if it drifts by more than "
                             "--rna-tolerance. Use it to detect changes between runs; omit it "
                             "and the value is simply reported.")
    parser.add_argument("--rna-tolerance", type=float, default=0.01,
                        help="Allowed drift for --rna-anchor (default: %(default)s).")
    return parser.parse_args()


def macro(frame):
    """Unweighted mean over cancers of each cancer's mean balanced accuracy."""
    return frame.groupby("tissue").balanced_accuracy.mean().mean()


def main():
    args = get_args()
    files = sorted(Path(args.tasks_dir).glob("seed_*.tsv"))
    if not files:
        raise SystemExit(f"No seed_*.tsv under {args.tasks_dir}")
    df = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)

    seeds = sorted(df.seed.unique())
    if len(seeds) != args.expect_seeds:
        raise SystemExit(
            f"Expected {args.expect_seeds} seeds, found {len(seeds)}: {seeds}. "
            "Some array tasks did not finish -- resubmit before merging."
        )
    tissues = sorted(df.tissue.unique())
    print(f"[merge] {len(files)} files, {len(seeds)} seeds, {len(tissues)} cancers, "
          f"{len(df)} rows", flush=True)

    output = Path(args.output_dir)
    fusion = df[df.analysis == "fusion"].drop(columns="analysis")
    native = df[df.analysis == "native"].drop(columns="analysis")
    fc.atomic_tsv(fusion, output / "fold_metrics.tsv")

    native_summary = (native.groupby(["combination", "tissue"])
                      .balanced_accuracy.agg(balanced_accuracy_mean="mean",
                                             balanced_accuracy_std="std",
                                             n_evaluations="size")
                      .reset_index().rename(columns={"combination": "method"}))
    fc.atomic_tsv(native_summary, output / "native_summary.tsv")

    # ----------------------------------------------------------------- report
    print(f"\n{'method':38s} {'macro BA':>9s}")
    print("-" * 48)
    values = {}
    for combination, space, fusion_kind in HEADLINE:
        subset = fusion[(fusion.combination == combination) & (fusion.space == space)
                        & (fusion.fusion == fusion_kind)]
        if subset.empty:
            print(f"{combination + '|' + space + '|' + fusion_kind:38s} {'MISSING':>9s}")
            continue
        value = macro(subset)
        values[(combination, space, fusion_kind)] = value
        print(f"{combination + '|' + space + '|' + fusion_kind:38s} {value:9.4f}")

    print(f"\n{'native modality':38s} {'macro BA':>9s}")
    print("-" * 48)
    for method in ("rna", "rppa", "meth"):
        subset = native[native.combination == method]
        if not subset.empty:
            print(f"{method:38s} {macro(subset):9.4f}")

    # Data-derived highlight set: cancers where native methylation beats native RNA.
    pivot = native_summary.pivot(index="tissue", columns="method",
                                 values="balanced_accuracy_mean")
    meth_win = sorted(pivot.index[pivot["meth"] > pivot["rna"]])
    print(f"\nCancers where native meth > native RNA (n={len(meth_win)}): {', '.join(meth_win)}")

    # ------------------------------------------------------- RNA-alone baseline
    rna_macro = values.get(("rna", "reference", "single"))
    print("\n" + "=" * 48)
    if rna_macro is None:
        raise SystemExit("No rna|reference|single rows -- the merge input is incomplete.")
    if args.rna_anchor is None:
        print(f"[info] RNA-alone macro BA: {rna_macro:.4f}  "
              f"(pass --rna-anchor {rna_macro:.4f} on later runs to catch drift)")
    else:
        drift = abs(rna_macro - args.rna_anchor)
        status = "OK" if drift <= args.rna_tolerance else "FAIL"
        print(f"[{status}] RNA-alone macro BA {rna_macro:.4f} vs expected {args.rna_anchor:.4f} "
              f"(drift {drift:.4f}, tolerance {args.rna_tolerance})")
        if drift > args.rna_tolerance:
            raise SystemExit(
                "The frozen RNA baseline moved beyond tolerance. Seeding, the split protocol "
                "or the inputs have changed -- do not trust the fusion numbers until this "
                "matches."
            )

    waterfall = [values.get(key) for key in HEADLINE[:2]] + [
        values.get(("rna+meth", "unrotated", "stacked_lr")),
        values.get(("rna+meth", "rotated", "stacked_lr")),
    ]
    if all(v is not None for v in waterfall):
        labels = ["RNA argmax", "RNA stacker", "+unrot meth", "+rot meth"]
        steps = " -> ".join(f"{label} {value:.3f}" for label, value in zip(labels, waterfall))
        print(f"[info] Waterfall: {steps}")
        total = waterfall[-1] - waterfall[0]
        recalibration = waterfall[1] - waterfall[0]
        if abs(total) > 1e-9:
            print(f"[info] Recalibration accounts for {100 * recalibration / total:.0f}% "
                  f"of the {total:+.3f} total gain.")

    print(f"\nWrote fold_metrics.tsv ({len(fusion)} rows) and native_summary.tsv "
          f"({len(native_summary)} rows) to {output}")


if __name__ == "__main__":
    main()

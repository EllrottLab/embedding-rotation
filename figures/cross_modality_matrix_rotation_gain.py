#!/usr/bin/env python
#Gain from Procrustes alignment over the unrotated (no-rotation) baseline for the 12 ordered pairs among RNA/Meth/RPPA/BF-93M at the shared 512-dim.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.append(os.path.abspath(".."))
from common import outfile_arg, outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin
from cross_modality_matrix_plotting import BA_LABEL, omics_labels

MODALITY_ORDER = ["rna", "meth", "rppa", "bf93m"]
FIXED_LABELS = {"bf93m": "BF-93M"}
COLOR_ROT = "#1f77b4"
COLOR_NOROT = "#b0b0b0"


def get_args():
    parser = argparse.ArgumentParser(description="Procrustes vs no-rotation transfer BA for RNA/Meth/RPPA/BF-93M pairs, grouped by target, with native BA as the ceiling.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py (must include the no_rotation condition).")
    parser.add_argument("-c", "--condition", default="procrustes_centered", help="Which rotation condition to compare against no_rotation.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_rotation_gain.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", type=outfile_arg, default="./tables/cross_modality_matrix_rotation_gain.csv", help="Output path for the raw-number CSV (None -> No Save).")
    return parser.parse_args()


def build_tables(df, condition, isect_dim):
    if "no_rotation" not in df["condition"].unique():
        raise SystemExit("No 'no_rotation' rows in the results parquet; run the crossmod_matrix_norotation_* jobs in run_experiments.sh, then cross_modality_matrix_combine.py.")
    df = df[df["source"].isin(MODALITY_ORDER) & df["target"].isin(MODALITY_ORDER) & (df["source"] != df["target"])]
    df = df[(df["source_dim"] == isect_dim) & (df["target_dim"] == isect_dim)]
    df = df[df["condition"].isin([condition, "no_rotation"])]

    # Mean over tissues/folds within a seed first, so the SD reflects seed-to-seed variation.
    per_seed = df.groupby(["source", "target", "condition", "seed"])["transfer_test_balanced"].mean().unstack("condition")
    per_seed["gain"] = per_seed[condition] - per_seed["no_rotation"]
    pair = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    pair.columns = [f"{c}_{s}" for c, s in pair.columns]
    pair = pair.rename(columns={
        f"{condition}_mean": "rotation_ba", f"{condition}_std": "rotation_ba_sd",
        "no_rotation_mean": "no_rotation_ba", "no_rotation_std": "no_rotation_ba_sd",
        "gain_mean": "gain", "gain_std": "gain_sd"}).reset_index()

    native = df[df["condition"] == condition].groupby(["target", "seed"])["test_balanced"].mean().groupby("target").mean()
    pair["native_ba"] = pair["target"].map(native)
    return pair


def plot_gain(pair, labels, outfile, plot_w=None, plot_h=None):
    opts = get_plot_options()
    plot_w = plot_w if plot_w is not None else opts["fullwidth"]
    plot_h = plot_h if plot_h is not None else 2.5
    margin = opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))
    lookup = pair.set_index(["source", "target"])

    bar_w = 0.38
    group_gap = 0.7
    x = 0.0
    tick_pos, tick_lab, group_edges = [], [], []
    for target in MODALITY_ORDER:
        sources = [s for s in MODALITY_ORDER if s != target]
        start = x
        for source in sources:
            r = lookup.loc[(source, target)]
            ax.bar(x - bar_w / 2, r["no_rotation_ba"], bar_w, color=COLOR_NOROT, zorder=3)
            ax.errorbar(x - bar_w / 2, r["no_rotation_ba"], yerr=r["no_rotation_ba_sd"], fmt="none", ecolor="black", elinewidth=1, capsize=2, zorder=4)
            ax.bar(x + bar_w / 2, r["rotation_ba"], bar_w, color=COLOR_ROT, zorder=3)
            ax.errorbar(x + bar_w / 2, r["rotation_ba"], yerr=r["rotation_ba_sd"], fmt="none", ecolor="black", elinewidth=1, capsize=2, zorder=4)
            tick_pos.append(x)
            tick_lab.append(labels[source])
            x += 1.0
        end = x - 1.0
        native = lookup.loc[(sources[0], target), "native_ba"]
        ax.hlines(native, start - 0.5, end + 0.5, color="black", linewidth=1.5, linestyle="--", alpha=0.5, zorder=1)
        ax.text((start + end) / 2, 1.0, f"To {labels[target]}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=plt.rcParams["axes.titlesize"])
        group_edges.append(end + 0.5 + group_gap / 2)
        x += group_gap

    for edge in group_edges[:-1]:
        ax.axvline(edge, color="lightgrey", linewidth=0.5, zorder=0)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.75, tick_pos[-1] + 0.75)
    ax.set_ylim(0, pair[["rotation_ba", "native_ba"]].to_numpy().max() * 1.1)
    ax.set_xlabel("Source")
    ax.set_ylabel(BA_LABEL)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="lightgrey", alpha=0.5)
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, side="left")

    handles = [Patch(facecolor=COLOR_NOROT, label="No Rotation"),
               Patch(facecolor=COLOR_ROT, label="Procrustes"),
               Line2D([0], [0], color="black", linewidth=1.5, linestyle="--", alpha=0.5, label="Native BA")]
    fig.canvas.draw()
    xlabel_bottom = ax.transAxes.inverted().transform(ax.xaxis.label.get_window_extent())[0, 1]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, xlabel_bottom - 0.04), bbox_transform=ax.transAxes,
               ncol=3, frameon=True, edgecolor="black", facecolor="white", borderaxespad=0)
    pad_canvas_for_legend(fig, base_w, base_h)
    outfile_save(fig, outfile, bbox_inches=None)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    pair = build_tables(df, args.condition, args.isect_dim)

    print("Procrustes gain over no rotation (mean BA, sd over seeds):")
    print(pair.round(4).to_string(index=False))

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    labels = omics_labels(args.isect_dim) | FIXED_LABELS
    plot_gain(pair, labels, args.outfile)


if __name__ == "__main__":
    main()

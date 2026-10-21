#!/usr/bin/env python3
#FFNN (400-anchor-matched and full-training-pool) vs Procrustes transfer BA for the RNA/Meth/RPPA/BF-93M pairs at the shared 512-dim, with native BA as the ceiling.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.append(os.path.abspath(".."))
from common import outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin
from crossmod_heatmap import omics_labels

MODALITY_ORDER = ["rna", "meth", "rppa", "bf93m"]
BA_LABEL = "Subtype Recognition (BA)"
FIXED_LABELS = {"bf93m": "BF-93M"}
CONDITIONS = ["ffnn_full_pool", "ffnn", "procrustes_centered"]
COLORS = {"ffnn": "#f669b3", "ffnn_full_pool": "#f669b3", "procrustes_centered": "#1f77b4"}
HATCHES = {"ffnn": "///", "ffnn_full_pool": None, "procrustes_centered": None}
COND_LABELS = {"ffnn": "FFNN (n=400)", "ffnn_full_pool": "FFNN (full pool)", "procrustes_centered": "Rotation (n=400)"}


def get_args():
    parser = argparse.ArgumentParser(description="No-rotation vs FFNN vs Procrustes transfer BA for RNA/Meth/RPPA/BF-93M pairs, grouped by target, with native BA as the ceiling.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from combine_crossmod_results.py (must include no_rotation and ffnn rows).")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", default="./svgs/fig57_crossmod_ffnn_comparison.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", default="./tables/fig57_crossmod_ffnn_comparison.csv", help="Output path for the raw-number CSV (None -> No Save).")
    parser.add_argument("--scale", type=float, default=1.0, help="Uniformly scale the saved SVG (e.g. 0.85 for 85%%) without changing layout proportions.")
    return parser.parse_args()


def build_tables(df, isect_dim):
    missing = set(CONDITIONS) - set(df["condition"].unique())
    if missing:
        raise SystemExit(f"Missing condition(s) {sorted(missing)} in the results parquet.")
    df = df[df["source"].isin(MODALITY_ORDER) & df["target"].isin(MODALITY_ORDER) & (df["source"] != df["target"])]
    df = df[(df["source_dim"] == isect_dim) & (df["target_dim"] == isect_dim)]
    df = df[df["condition"].isin(CONDITIONS)]

    # Mean over tissues/folds within a seed first, so the SD reflects seed-to-seed variation.
    per_seed = df.groupby(["source", "target", "condition", "seed"])["transfer_test_balanced"].mean().unstack("condition")
    pair = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    pair.columns = [f"{c}_{s}" for c, s in pair.columns]
    pair = pair.rename(columns={f"{c}_mean": f"{c}_ba" for c in CONDITIONS} | {f"{c}_std": f"{c}_ba_sd" for c in CONDITIONS}).reset_index()

    native = df[df["condition"] == "procrustes_centered"].groupby(["target", "seed"])["test_balanced"].mean().groupby("target").mean()
    pair["native_ba"] = pair["target"].map(native)
    return pair


def plot_comparison(pair, labels, outfile, plot_w=None, plot_h=None, scale=1.0):
    opts = get_plot_options()
    plot_w = plot_w if plot_w is not None else opts["fullwidth"]
    plot_h = plot_h if plot_h is not None else 2.5
    margin = opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))
    lookup = pair.set_index(["source", "target"])

    bar_w = 0.26
    offsets = {c: (i - (len(CONDITIONS) - 1) / 2) * bar_w for i, c in enumerate(CONDITIONS)}
    group_gap = 0.7
    x = 0.0
    tick_pos, tick_lab, group_edges = [], [], []
    for target in MODALITY_ORDER:
        sources = [s for s in MODALITY_ORDER if s != target]
        start = x
        for source in sources:
            r = lookup.loc[(source, target)]
            for c in CONDITIONS:
                ax.bar(x + offsets[c], r[f"{c}_ba"], bar_w, color=COLORS[c], hatch=HATCHES[c], zorder=3)
                ax.errorbar(x + offsets[c], r[f"{c}_ba"], yerr=r[f"{c}_ba_sd"], fmt="none", ecolor="black", elinewidth=1, capsize=2, zorder=4)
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
    ymax = pair[[f"{c}_ba" for c in CONDITIONS] + ["native_ba"]].to_numpy().max()
    ax.set_ylim(0, ymax * 1.1)
    ax.set_xlabel("Source")
    ax.set_ylabel(BA_LABEL)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="lightgrey", alpha=0.5)
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, side="left")

    handles = [Patch(facecolor=COLORS[c], hatch=HATCHES[c], edgecolor="black", linewidth=0.5, label=COND_LABELS[c]) for c in CONDITIONS]
    handles.append(Line2D([0], [0], color="black", linewidth=1.5, linestyle="--", alpha=0.5, label="Native Baseline"))
    fig.canvas.draw()
    xlabel_bottom = ax.transAxes.inverted().transform(ax.xaxis.label.get_window_extent())[0, 1]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, xlabel_bottom - 0.04), bbox_transform=ax.transAxes,
               ncol=4, frameon=True, edgecolor="black", facecolor="white", borderaxespad=0, title="Mean BA:")
    pad_canvas_for_legend(fig, base_w, base_h)
    outfile_save(fig, outfile, bbox_inches=None, scale=scale)
    return fig


def plot_comparison_vertical(pair, labels, outfile, plot_w=None, plot_h=None, scale=1.0):
    opts = get_plot_options()
    plot_w = plot_w if plot_w is not None else 2.5 * 0.95
    plot_h = plot_h if plot_h is not None else 4.311
    margin = opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))
    lookup = pair.set_index(["source", "target"])

    bar_w = 0.26
    offsets = {c: (i - (len(CONDITIONS) - 1) / 2) * bar_w for i, c in enumerate(CONDITIONS)}
    group_gap = 0.7
    y = 0.0
    tick_pos, tick_lab, group_edges = [], [], []
    for target in MODALITY_ORDER:
        sources = [s for s in MODALITY_ORDER if s != target]
        start = y
        for source in sources:
            r = lookup.loc[(source, target)]
            for c in CONDITIONS:
                ax.barh(y + offsets[c], r[f"{c}_ba"], bar_w, color=COLORS[c], hatch=HATCHES[c], zorder=3)
                ax.errorbar(r[f"{c}_ba"], y + offsets[c], xerr=r[f"{c}_ba_sd"], fmt="none", ecolor="black", elinewidth=1, capsize=2, zorder=4)
            tick_pos.append(y)
            tick_lab.append(labels[source])
            y += 1.0
        end = y - 1.0
        native = lookup.loc[(sources[0], target), "native_ba"]
        ax.vlines(native, start - 0.5, end + 0.5, color="black", linewidth=1.5, linestyle="--", alpha=0.5, zorder=1)
        ax.text(1.02, (start + end) / 2, f"To {labels[target]}", transform=ax.get_yaxis_transform(), rotation=270, rotation_mode="anchor", ha="center", va="bottom", fontsize=plt.rcParams["axes.titlesize"], color="dimgrey")
        group_edges.append(end + 0.5 + group_gap / 2)
        y += group_gap

    for edge in group_edges[:-1]:
        ax.axhline(edge, color="lightgrey", linewidth=0.5, zorder=0)

    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_lab)
    ax.set_ylim(tick_pos[-1] + 0.75, -0.75)
    xmax = pair[[f"{c}_ba" for c in CONDITIONS] + ["native_ba"]].to_numpy().max()
    ax.set_xlim(0, xmax * 1.1)
    ax.set_ylabel("Source")
    ax.set_xlabel(BA_LABEL)
    ax.set_title("No Decode Transform")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="lightgrey", alpha=0.5)
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, margin_in=1.0, side="left")

    handles = [Patch(facecolor=COLORS[c], hatch=HATCHES[c], edgecolor="black", linewidth=0.5, label=COND_LABELS[c]) for c in CONDITIONS]
    handles.append(Line2D([0], [0], color="black", linewidth=1.5, linestyle="--", alpha=0.5, label="Native Baseline"))
    fig.canvas.draw()
    xlabel_bottom = ax.transAxes.inverted().transform(ax.xaxis.label.get_window_extent())[0, 1]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, xlabel_bottom - 0.04), bbox_transform=ax.transAxes,
               ncol=2, frameon=True, edgecolor="black", facecolor="white", borderaxespad=0, title="Mean BA:")
    pad_canvas_for_legend(fig, base_w, base_h)
    outfile_save(fig, outfile, bbox_inches=None, scale=scale)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    pair = build_tables(df, args.isect_dim)

    print("No-rotation vs FFNN vs Procrustes transfer BA (mean BA, sd over seeds):")
    print(pair.round(4).to_string(index=False))

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    labels = omics_labels(args.isect_dim) | FIXED_LABELS
    plot_comparison(pair, labels, args.outfile, scale=args.scale)
    vertical_outfile = args.outfile[:-4] + "_vertical.svg" if args.outfile else None
    plot_comparison_vertical(pair, labels, vertical_outfile, scale=args.scale)


if __name__ == "__main__":
    main()

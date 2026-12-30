#!/usr/bin/env python
#FFNN vs Rotation transfer BA for the RNA/Meth/RPPA/BF-93M pairs, in two evaluation spaces: embedding space (both methods scored against the real target embeddings) and input space (both scored against the real measured target features). Pairs targeting BF-93M are embedding space only, since it has neither a decoder nor a measured feature space of its own.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.append(os.path.abspath(".."))
from common import outfile_arg, pad_canvas_for_legend, get_plot_options, set_ylabel_margin
from cross_modality_matrix_plotting import omics_labels, save_scaled
import cross_modality_matrix_common as cc

MODALITY_ORDER = ["rna", "meth", "rppa", "bf93m"]
BA_LABEL = "Subtype Recognition (BA)"
FIXED_LABELS = {"bf93m": "BF-93M"}

# Embedding space: source embedding -> target embedding, scored against the real target embeddings.
# Input space: FFNN maps measured source features straight to measured target features (no
# autoencoder anywhere), rotation goes embed -> rotate -> decode; both are scored against the real
# measured target features. The condition names still say "raw"; that's the data's spelling of
# input space, left alone so the stored results don't have to be rewritten.
EMBEDDING_CONDITIONS = ["ffnn", "procrustes_centered"]
INPUT_CONDITIONS = ["ffnn_raw", "rotation_raw"]
# Input space leads and is drawn at full strength; embedding space follows, faded. The figure's
# point is the input-space result, so that's what gets the visual weight.
CONDITIONS = INPUT_CONDITIONS + EMBEDDING_CONDITIONS

METHOD_COLORS = {"ffnn": "#f669b3", "procrustes_centered": "#1f77b4",
                 "ffnn_raw": "#f669b3", "rotation_raw": "#1f77b4"}
COND_LABELS = {"ffnn": "FFNN (Embedding space)", "procrustes_centered": "Rotation (Embedding space)",
               "ffnn_raw": "FFNN (Input space)", "rotation_raw": "Rotation (Input space)"}
COND_LABELS_SHORT = {"ffnn": "FFNN (Embedding)", "procrustes_centered": "Rotation (Embedding)",
                     "ffnn_raw": "FFNN (Input)", "rotation_raw": "Rotation (Input)"}
EMBEDDING_ALPHA = 0.55  # embedding-space bars reuse their method's color, just faded

# The two spaces have different ceilings: a classifier on the real target embeddings vs one on the
# real measured features. Meth differs by ~0.04 BA between them, so one shared line would lie.
# Input space first and dashed (the more prominent style), embedding space dotted, matching the
# bar emphasis above.
NATIVE_SOURCES = {"input": "ffnn_raw", "embedding": "procrustes_centered"}
NATIVE_STYLE = {"input": dict(alpha=0.5, linestyle="--"),
                "embedding": dict(alpha=0.5, linestyle=":")}
# The input-space ceiling is the genuinely native one (a classifier on the real measured
# features); the embedding-space ceiling is a classifier on the embedded representation.
NATIVE_LABELS = {"input": "Native Baseline", "embedding": "Embedded Baseline"}

BAR_W = 0.26
THIN_BAR_W = 0.17  # 4-bar clusters, so they fit the footprint a 2-bar cluster used
SUB_GAP = 0.09  # gap between the input-space pair and the embedding-space pair within a 4-bar cluster


def cond_alpha(c):
    return EMBEDDING_ALPHA if c in EMBEDDING_CONDITIONS else 1.0


def conditions_for_target(target):
    """BF-93M has no decoder and no measured feature space, so it's embedding space only."""
    return CONDITIONS if cc.has_decoder(target) else EMBEDDING_CONDITIONS


def bar_layout(conds):
    '''Offsets (centered on 0) and bar width for one source's bar cluster.'''
    n = len(conds)
    if n <= 2:
        return [(i - (n - 1) / 2) * BAR_W for i in range(n)], BAR_W
    centers, pos = [], 0.0
    for i in range(n):
        if i == len(INPUT_CONDITIONS):
            pos += SUB_GAP
        centers.append(pos)
        pos += THIN_BAR_W
    mid = (centers[0] + centers[-1]) / 2
    return [c - mid for c in centers], THIN_BAR_W


def get_args():
    parser = argparse.ArgumentParser(description="FFNN vs Rotation transfer BA in embedding space and input space, grouped by target, with each space's native BA as its ceiling.")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py.")
    parser.add_argument("-d", "--isect-dim", type=int, default=512, help="Shared dim for RNA/Meth/RPPA (BF-93M is fixed at 512).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_by_space.svg", help="Output path for figure (None -> No Save).")
    parser.add_argument("-t", "--table", type=outfile_arg, default="./tables/cross_modality_matrix_by_space.csv", help="Output path for the raw-number CSV (None -> No Save).")
    parser.add_argument("--scale", type=float, default=1.0, help="Uniformly scale the saved SVG (e.g. 0.85 for 85%%) without changing layout proportions.")
    return parser.parse_args()


def build_tables(df, isect_dim):
    missing = set(EMBEDDING_CONDITIONS) - set(df["condition"].unique())
    if missing:
        raise SystemExit(f"Missing condition(s) {sorted(missing)} in the results parquet.")
    df = df[df["source"].isin(MODALITY_ORDER) & df["target"].isin(MODALITY_ORDER) & (df["source"] != df["target"])]
    df = df[(df["source_dim"] == isect_dim) & (df["target_dim"] == isect_dim)]
    df = df[df["condition"].isin(CONDITIONS)]

    # Mean over tissues/folds within a seed first, so the SD reflects seed-to-seed variation.
    per_seed = df.groupby(["source", "target", "condition", "seed"])["transfer_test_balanced"].mean().unstack("condition")
    pair = per_seed.groupby(["source", "target"]).agg(["mean", "std"])
    pair.columns = [f"{c}_{s}" for c, s in pair.columns]
    present = [c for c in CONDITIONS if c in per_seed.columns]
    pair = pair.rename(columns={f"{c}_mean": f"{c}_ba" for c in present} | {f"{c}_std": f"{c}_ba_sd" for c in present}).reset_index()

    for setting, cond in NATIVE_SOURCES.items():
        native = df[df["condition"] == cond].groupby(["target", "seed"])["test_balanced"].mean().groupby("target").mean()
        pair[f"native_{setting}"] = pair["target"].map(native)
    return pair


def _native_cols(pair):
    return [f"native_{s}" for s in NATIVE_SOURCES if f"native_{s}" in pair.columns]


def _legend_handles(short=False):
    """short=True for the narrow vertical variant, where the full labels crowd the legend."""
    cond_labels = COND_LABELS_SHORT if short else COND_LABELS
    handles = [Patch(facecolor=METHOD_COLORS[c], alpha=cond_alpha(c), edgecolor="black", linewidth=0.5, label=cond_labels[c])
               for c in CONDITIONS]
    handles += [Line2D([0], [0], color="black", linewidth=1.5, label=NATIVE_LABELS[s], **NATIVE_STYLE[s])
                for s in NATIVE_SOURCES]
    return handles


def plot_comparison(pair, labels, outfile, plot_w=None, plot_h=None, scale=1.0):
    opts = get_plot_options()
    plot_w = plot_w if plot_w is not None else opts["fullwidth"]
    plot_h = plot_h if plot_h is not None else 2.5
    margin = opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))
    lookup = pair.set_index(["source", "target"])

    group_gap = 0.7
    x = 0.0
    tick_pos, tick_lab, group_edges = [], [], []
    for target in MODALITY_ORDER:
        sources = [s for s in MODALITY_ORDER if s != target]
        conds = conditions_for_target(target)
        offsets, bar_w = bar_layout(conds)
        start = x
        for source in sources:
            r = lookup.loc[(source, target)]
            for c, off in zip(conds, offsets):
                val = r.get(f"{c}_ba")
                if pd.isna(val):
                    continue
                ax.bar(x + off, val, bar_w, color=METHOD_COLORS[c], alpha=cond_alpha(c), zorder=3)
                ax.errorbar(x + off, val, yerr=r.get(f"{c}_ba_sd"), fmt="none", ecolor="black", elinewidth=1, capsize=2, zorder=4)
            tick_pos.append(x)
            tick_lab.append(labels[source])
            x += 1.0
        end = x - 1.0
        for setting in NATIVE_SOURCES:
            native = lookup.loc[(sources[0], target), f"native_{setting}"]
            if pd.isna(native):
                continue
            ax.hlines(native, start - 0.5, end + 0.5, color="black", linewidth=1.5, zorder=1, **NATIVE_STYLE[setting])
        ax.text((start + end) / 2, 1.0, f"To {labels[target]}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=plt.rcParams["axes.titlesize"])
        group_edges.append(end + 0.5 + group_gap / 2)
        x += group_gap

    for edge in group_edges[:-1]:
        ax.axvline(edge, color="lightgrey", linewidth=0.5, zorder=0)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.75, tick_pos[-1] + 0.75)
    ba_cols = [f"{c}_ba" for c in CONDITIONS if f"{c}_ba" in pair.columns]
    ymax = np.nanmax(pair[ba_cols + _native_cols(pair)].to_numpy(dtype=float))
    ax.set_ylim(0, ymax * 1.1)
    ax.set_xlabel("Source")
    ax.set_ylabel(BA_LABEL)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="lightgrey", alpha=0.5)
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, side="left")

    fig.canvas.draw()
    xlabel_bottom = ax.transAxes.inverted().transform(ax.xaxis.label.get_window_extent())[0, 1]
    fig.legend(handles=_legend_handles(), loc="upper left", bbox_to_anchor=(0.0, xlabel_bottom - 0.04), bbox_transform=ax.transAxes,
               ncol=3, frameon=True, edgecolor="black", facecolor="white", borderaxespad=0, title="Mean BA:")
    pad_canvas_for_legend(fig, base_w, base_h)
    save_scaled(fig, outfile, scale=scale, bbox_inches=None)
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

    group_gap = 0.7
    y = 0.0
    tick_pos, tick_lab, group_edges = [], [], []
    for target in MODALITY_ORDER:
        sources = [s for s in MODALITY_ORDER if s != target]
        conds = conditions_for_target(target)
        offsets, bar_w = bar_layout(conds)
        start = y
        for source in sources:
            r = lookup.loc[(source, target)]
            for c, off in zip(conds, offsets):
                val = r.get(f"{c}_ba")
                if pd.isna(val):
                    continue
                ax.barh(y + off, val, bar_w, color=METHOD_COLORS[c], alpha=cond_alpha(c), zorder=3)
                ax.errorbar(val, y + off, xerr=r.get(f"{c}_ba_sd"), fmt="none", ecolor="black", elinewidth=1, capsize=2, zorder=4)
            tick_pos.append(y)
            tick_lab.append(labels[source])
            y += 1.0
        end = y - 1.0
        for setting in NATIVE_SOURCES:
            native = lookup.loc[(sources[0], target), f"native_{setting}"]
            if pd.isna(native):
                continue
            ax.vlines(native, start - 0.5, end + 0.5, color="black", linewidth=1.5, zorder=1, **NATIVE_STYLE[setting])
        ax.text(1.02, (start + end) / 2, f"To {labels[target]}", transform=ax.get_yaxis_transform(), rotation=270, rotation_mode="anchor", ha="center", va="bottom", fontsize=8, color="dimgrey")
        group_edges.append(end + 0.5 + group_gap / 2)
        y += group_gap

    for edge in group_edges[:-1]:
        ax.axhline(edge, color="lightgrey", linewidth=0.5, zorder=0)

    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_lab)
    ax.set_ylim(tick_pos[-1] + 0.75, -0.75)
    ba_cols = [f"{c}_ba" for c in CONDITIONS if f"{c}_ba" in pair.columns]
    xmax = np.nanmax(pair[ba_cols + _native_cols(pair)].to_numpy(dtype=float))
    ax.set_xlim(0, xmax * 1.1)
    ax.set_ylabel("Source")
    ax.set_xlabel(BA_LABEL)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="lightgrey", alpha=0.5)
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, margin_in=1.0, side="left")

    fig.canvas.draw()
    xlabel_bottom = ax.transAxes.inverted().transform(ax.xaxis.label.get_window_extent())[0, 1]
    fig.legend(handles=_legend_handles(short=True), loc="upper left", bbox_to_anchor=(0.0, xlabel_bottom - 0.04), bbox_transform=ax.transAxes,
               ncol=2, frameon=True, edgecolor="black", facecolor="white", borderaxespad=0, title="Mean BA:")
    pad_canvas_for_legend(fig, base_w, base_h)
    save_scaled(fig, outfile, scale=scale, bbox_inches=None)
    return fig


def main():
    args = get_args()
    df = pd.read_parquet(args.results)
    pair = build_tables(df, args.isect_dim)

    print("FFNN vs Rotation transfer BA, embedding space and input space (mean BA, sd over seeds):")
    print(pair.round(4).to_string(index=False))

    if args.table is not None:
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        pair.to_csv(args.table, index=False)
        print(f"\nwrote {len(pair)} rows -> {args.table}")

    labels = omics_labels(args.isect_dim) | FIXED_LABELS
    plot_comparison(pair, labels, args.outfile, scale=args.scale)
    vertical_outfile = os.path.splitext(args.outfile)[0] + "_vertical.svg" if args.outfile else None
    plot_comparison_vertical(pair, labels, vertical_outfile, scale=args.scale)


if __name__ == "__main__":
    main()

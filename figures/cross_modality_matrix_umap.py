#!/usr/bin/env python
#UMAP of native source, native target, and source rotated into target space, to show Procrustes rotation preserves embedding spread (unlike MSE-trained FFNN transforms, which collapse toward the target centroid).

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
import umap

sys.path.append(os.path.abspath(".."))
from common import outfile_arg, outfile_save, get_plot_options, load_tcga_types
from cross_modality_matrix_plotting import omics_labels, get_label_colors
from embkit.align import procrustes_scale_centered
import cross_modality_matrix_common as cc

FIXED_LABELS = {"bf37m": "BF-37M", "bf50m": "BF-50M", "bf93m": "BF-93M", "bf127m": "BF-127M", "bf147m": "BF-147M",
                 "gigapath": "GigaPath", "gigapath_attn": "GigaPath-attn"}

np.random.seed(123)


def get_args():
    parser = argparse.ArgumentParser(description="UMAP of native source/target and source rotated into target space, to show rotation preserves spread (no MSE-style centroid collapse).")
    parser.add_argument("-s", "--source", default="rna", choices=sorted(cc.MODALITY_SPECS), help="Source modality (default: rna).")
    parser.add_argument("--target", default="bf93m", choices=sorted(cc.MODALITY_SPECS), help="Target modality (default: bf93m; both are natively 512-dim, so no zero-padding).")
    parser.add_argument("-r", "--results", default="../results/crossmod_matrix/crossmod_matrix_results.parquet", help="Combined results parquet from cross_modality_matrix_combine.py.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Shared dim (default: 512, both modalities' native size).")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Procrustes anchor count, matching the main results' standard anchor budget (default: 400).")
    parser.add_argument("--seed", type=int, default=42, help="Anchor-sampling seed (default: 42, the first of the paper's 5 standard seeds).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_matrix_umap.svg", help="Output path for figure (None -> No Save).")
    return parser.parse_args()


def lim_calc(*point_sets, zoom=0.92):
    pts = np.vstack(point_sets)
    x_lo, x_hi = pts[:, 0].min() - 1, pts[:, 0].max() + 1
    y_lo, y_hi = pts[:, 1].min() - 1, pts[:, 1].max() + 1
    span = max(x_hi - x_lo, y_hi - y_lo) * zoom
    x_mid, y_mid = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
    return (x_mid - span / 2, x_mid + span / 2), (y_mid - span / 2, y_mid + span / 2)


def umap_scatter(ax, coords, tissue_labels, colors, title, ba=None):
    labels_arr = np.array(tissue_labels)
    for t in sorted(set(labels_arr)):
        mask = labels_arr == t
        ax.scatter(coords[mask, 0], coords[mask, 1], s=4, alpha=0.7, color=colors[t], zorder=2, linewidths=0)
    ax.set_title(title, loc="left")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    if ba is not None:
        ax.text(0.98, 0.02, f"BA={ba:.3f}", transform=ax.transAxes, fontsize=7, va="bottom", ha="right")


def native_ba(df, modality, dim, condition="procrustes_centered"):
    """Mean native BA for a modality (pooled over whichever sources pair into it), from the main
    results parquet (same aggregation the omics matrix uses), so this matches what's already reported elsewhere."""
    d = df[(df.condition == condition) & (df.target == modality) & (df.target_dim == dim)]
    return d.groupby("seed")["test_balanced"].mean().mean()


def transfer_ba(df, source, target, dim, condition="procrustes_centered"):
    """Mean transfer BA for source->target, same aggregation as native_ba."""
    d = df[(df.condition == condition) & (df.source == source) & (df.target == target)
           & (df.source_dim == dim) & (df.target_dim == dim)]
    return d.groupby("seed")["transfer_test_balanced"].mean().mean()


def measured_legend_height(handles, ncol, **legend_kwargs):
    fig_tmp, ax_tmp = plt.subplots()
    leg = ax_tmp.legend(handles=handles, ncol=ncol, **legend_kwargs)
    fig_tmp.canvas.draw()
    height_in = leg.get_window_extent(fig_tmp.canvas.get_renderer()).height / fig_tmp.dpi
    plt.close(fig_tmp)
    return height_in


def build_figure(source, target, dim, n_anchors, seed, outfile, results_path):
    src_table = cc.load_modality_table(source, dim=dim)
    tgt_table = cc.load_modality_table(target, dim=dim)
    overlap = src_table.index.intersection(tgt_table.index)
    src_table, tgt_table = src_table.loc[overlap], tgt_table.loc[overlap]

    tissue_map = load_tcga_types().map(lambda x: x.split("_")[0]).loc[overlap]
    colors = get_label_colors(tissue_map.values)

    rng = np.random.default_rng(seed)
    anchor_ids = rng.choice(overlap, min(n_anchors, len(overlap)), replace=False)
    held_out = overlap.difference(anchor_ids)

    R, k, Xmean, Ymean, _S = procrustes_scale_centered(
        src_table.loc[anchor_ids].to_numpy(), tgt_table.loc[anchor_ids].to_numpy())
    src_aligned_heldout = (src_table.loc[held_out].to_numpy() - Xmean).dot(R) * k + Ymean

    src_native_arr = src_table.loc[held_out].to_numpy()
    tgt_native_arr = tgt_table.loc[held_out].to_numpy()
    tissue_heldout = tissue_map.loc[held_out].values

    scaler_src = StandardScaler().fit(src_native_arr)
    reducer_src = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_src.transform(src_native_arr))
    r_src_native = reducer_src.transform(scaler_src.transform(src_native_arr))

    scaler_tgt = StandardScaler().fit(tgt_native_arr)
    reducer_tgt = umap.UMAP(random_state=123, n_jobs=1).fit(scaler_tgt.transform(tgt_native_arr))
    r_tgt_native = reducer_tgt.transform(scaler_tgt.transform(tgt_native_arr))
    r_src_aligned = reducer_tgt.transform(scaler_tgt.transform(src_aligned_heldout))

    src_xlim, src_ylim = lim_calc(r_src_native)
    tgt_xlim, tgt_ylim = lim_calc(r_tgt_native, r_src_aligned)

    name_lookup = omics_labels(dim) | FIXED_LABELS
    src_name, tgt_name = name_lookup[source], name_lookup[target]

    results_df = pd.read_parquet(results_path)
    aligned_ba = transfer_ba(results_df, source, target, dim)
    src_ba = native_ba(results_df, source, dim)
    tgt_ba = native_ba(results_df, target, dim)

    opts = get_plot_options()
    side = opts["thirdwidth"]
    gap = opts["thirdwidth_gap"]
    left_margin, bottom_margin, title_gap = 0.2, 0.2, 0.3
    legend_gap = 0.15

    tissues_sorted = sorted(colors)
    handles = [Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=colors[t], markeredgewidth=0, markersize=5, label=t) for t in tissues_sorted]
    legend_kwargs = dict(title="Tissue", columnspacing=0.8, fontsize=6, title_fontsize=7, frameon=False, handletextpad=0.3, labelspacing=0.3)
    legend_h = measured_legend_height(handles, ncol=9, **legend_kwargs)

    fig_w = left_margin + 3 * side + 2 * gap
    fig_h = bottom_margin + legend_h + legend_gap + title_gap + side
    fig = plt.figure(figsize=(fig_w, fig_h))

    panels_y0 = bottom_margin + legend_h + legend_gap

    def add_ax(i):
        x0 = left_margin + i * (side + gap)
        return fig.add_axes([x0 / fig_w, panels_y0 / fig_h, side / fig_w, side / fig_h])

    ax_src = add_ax(0)
    ax_tgt = add_ax(1)
    ax_aligned = add_ax(2)
    ax_legend = fig.add_axes([left_margin / fig_w, bottom_margin / fig_h, (3 * side + 2 * gap) / fig_w, legend_h / fig_h])

    umap_scatter(ax_src, r_src_native, tissue_heldout, colors, src_name, ba=src_ba)
    ax_src.set_xlim(*src_xlim)
    ax_src.set_ylim(*src_ylim)

    umap_scatter(ax_tgt, r_tgt_native, tissue_heldout, colors, tgt_name, ba=tgt_ba)
    ax_tgt.set_xlim(*tgt_xlim)
    ax_tgt.set_ylim(*tgt_ylim)

    umap_scatter(ax_aligned, r_src_aligned, tissue_heldout, colors, f"{src_name} Aligned to {tgt_name}", ba=aligned_ba)
    ax_aligned.set_xlim(*tgt_xlim)
    ax_aligned.set_ylim(*tgt_ylim)

    ax_legend.set_xticks([])
    ax_legend.set_yticks([])
    for spine in ax_legend.spines.values():
        spine.set_visible(False)
    ax_legend.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=9, **legend_kwargs)

    outfile_save(fig, outfile)
    return fig


def main():
    args = get_args()
    build_figure(args.source, args.target, args.dim, args.anchors, args.seed, args.outfile, args.results)


if __name__ == "__main__":
    main()

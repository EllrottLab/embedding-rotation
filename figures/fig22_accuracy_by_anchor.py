#!/usr/bin/env python

import argparse
import json
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
sys.path.append(os.path.abspath(".."))
from common import outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from learning curve scripts, formats data, and creates alignment learning curve figure (for anchors in procrustes alignment)")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from genesplit_alignment_learning_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig22_accuracy_by_anchor.svg", help="Path to save the figure or None to skip. (Ex: ../figures/svgs/fig22_accuracy_by_anchor.svg).")
    parser.add_argument("-d", "--dim", type=int, default=None, help="Latent dimension to focus plot on (default: None, no highlight).")
    parser.add_argument("-a", "--anchors", type=int, default=None, help="Anchor count to label on the focused dim's curve (requires --dim; default: None, no label).")
    parser.add_argument("-y", "--ylim", nargs=2, type=float, default=[0.375, 0.875], help="Y-axis limits as two floats, low high (default: 0.375 0.75).")
    parser.add_argument("-sj", "--source_jsonpath", type=str, default=None, help="Path to the OTHER direction's learning-curve JSON, used for stats. (default: None, matches gs learning curve).") # THIS IS AWFUL, BUT I CANT THINK OF A BETTER NAME RN
    parser.add_argument("--savestats", action="store_true", help="Save the stats output from prepare_data (default: No Save).")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: None, no title).")
    return parser.parse_args()

def load_learning_curve(jsonpath: str):
    '''Load a learning curve JSON into DataFrame with the benchmark_ba / benchmark_ba_embedded / seed_benchmark_ba reference values (None if absent).
    JSON: {"benchmark_ba": float, "benchmark_ba_embedded": {dim: float} (optional), "seed_benchmark_ba": {seed: float} (optional), "data": {dim: {seed or "no-seed": [records]}}}'''
    with open(jsonpath) as f:
        doc = json.load(f)
    data = doc.get("data", doc)
    benchmark_ba = doc.get("benchmark_ba")
    benchmark_ba_embedded = doc.get("benchmark_ba_embedded")
    seed_benchmark_ba = doc.get("seed_benchmark_ba")
    rows = []
    for dim_val in data.values():
        for records in dim_val.values():
            rows.extend(records)
    df = pd.DataFrame(rows)
    if "rotation" in df.columns:
        df = df.drop(columns=["rotation"])
    return df, benchmark_ba, benchmark_ba_embedded, seed_benchmark_ba

def get_mean_se(df, value_col):
    if "seed" in df.columns:
        df = df.groupby(["num_anchors", "seed"])[value_col].mean().reset_index()
    ovr = df.groupby("num_anchors")[value_col].agg(["mean", "std", "count"]).reset_index()
    ovr["se"] = ovr["std"] / np.sqrt(ovr["count"])
    return ovr

def report_lcu_stats(
        jsonpath: str = "../results/gene_split/tcga_genesplit_alignment_learning_curve.json",
        dims = [64, 128, 256, 512, 768, 1024, 1280],
        anchors = (10, 400),
        savestats: bool = False,
        statpath = None,
        source_ceiling: float = None,
        source_ceiling_embedded: dict = None):
    '''Reports BA (and RMSD, if present) at fixed anchor counts vs. ceiling baseline BA, one row per dim.
    If the JSON also has a no-decode ("ba_embedded") metric, reports that curve and this file's own
    (dim-dependent) embedded ceiling alongside the full-transform ("ba") metric.
            source_ceiling: optional source cohort native ceiling to test the top dim's BA@400 against.
            source_ceiling_embedded: optional source cohort embedded ceiling, a dim-keyed dict (same shape
                as benchmark_ba_embedded from the source direction's own JSON), to test No Decode BA@400 against.'''

    df, benchmark_ba, benchmark_ba_embedded, seed_benchmark_ba = load_learning_curve(jsonpath)
    mean_ceiling = np.mean(list(seed_benchmark_ba.values())) if seed_benchmark_ba else None
    mean_ceiling_se = np.std(list(seed_benchmark_ba.values()), ddof=1) / np.sqrt(len(seed_benchmark_ba)) if seed_benchmark_ba else None
    if mean_ceiling is not None: # Ceiling is reported as the mean across seeds, not the max (avoids overstating the native benchmark off a lucky seed)
        benchmark_ba = mean_ceiling
    has_rmsd = "tissue" in df.columns and "rmsd" in df.columns
    has_embedded = "ba_embedded" in df.columns and df["ba_embedded"].notna().any()
    dims = [d for d in dims if d in df["dim"].unique()]

    direction_str = os.path.basename(jsonpath).split("_alignment_learning_curve")[0]
    if "_to_" in direction_str:
        source_label, target_label = (p.upper() for p in direction_str.split("_to_"))
    else:
        source_label, target_label = "Source", "Target"

    print("\n### ALIGNMENT LEARNING CURVE: RMSD/BA BY ANCHOR COUNT, PER LATENT DIM ###")
    print(f"{target_label} native ceiling (reference, not anchor-dependent): {benchmark_ba:.4f}")
    if mean_ceiling is not None:
        print(f"{target_label} native mean (across {len(seed_benchmark_ba)} seeds, reference, not anchor-dependent): {mean_ceiling:.4f} ± {mean_ceiling_se:.4f}")
    print("(mean ± SE across seeds)")
    cols = [("Dim", 8)]
    for a in anchors:
        if has_rmsd:
            cols.append((f"RMSD@{a}", 18))
        cols.append((f"BA@{a}", 18))
    if has_rmsd:
        cols.append(("RMSD@All", 18))
    header = "".join(f"{name:<{width}}" for name, width in cols)
    print(header)
    print("-" * len(header))

    dim_tables = []
    for dim in dims:
        ba_df = df[pd.to_numeric(df["num_anchors"], errors="coerce").notna() & (df["dim"] == dim)]
        if has_rmsd:
            ba_df = ba_df[ba_df["tissue"].notna()]
        ba_ovr = get_mean_se(ba_df, "ba")
        dim_table = ba_ovr.rename(columns={"mean": "ba_mean", "std": "ba_std", "count": "ba_count", "se": "ba_se"})

        if has_rmsd:
            rmsd_df = df[pd.to_numeric(df["num_anchors"], errors="coerce").notna() & df["tissue"].isna() & (df["dim"] == dim)]
            rmsd_ovr = get_mean_se(rmsd_df, "rmsd")
            dim_table = dim_table.merge(rmsd_ovr.rename(columns={"mean": "rmsd_mean", "std": "rmsd_std", "count": "rmsd_count", "se": "rmsd_se"}), on="num_anchors")

            rmsd_ceiling = df[(df["num_anchors"] == "all") & (df["dim"] == dim)].dropna(subset=["rmsd"])
            rmsd_ceiling_by_seed = rmsd_ceiling.groupby("seed")["rmsd"].mean()
            rmsd_ceiling_mean = rmsd_ceiling_by_seed.mean()
            rmsd_ceiling_se = rmsd_ceiling_by_seed.std() / np.sqrt(len(rmsd_ceiling_by_seed))
            dim_table["rmsd_ceiling_mean"] = rmsd_ceiling_mean
            dim_table["rmsd_ceiling_se"] = rmsd_ceiling_se

        row = [str(dim)]
        for a in anchors:
            r = dim_table[dim_table.num_anchors == a].iloc[0]
            if has_rmsd:
                row.append(f"{r['rmsd_mean']:.4f} ± {r['rmsd_se']:.4f}")
            row.append(f"{r['ba_mean']:.4f} ± {r['ba_se']:.4f}")
        if has_rmsd:
            row.append(f"{rmsd_ceiling_mean:.4f} ± {rmsd_ceiling_se:.4f}")
        print("".join(f"{val:<{width}}" for val, (_, width) in zip(row, cols)))

        dim_table.insert(0, "dim", dim)
        dim_tables.append(dim_table)
    print()

    table = pd.concat(dim_tables, ignore_index=True)

    if 400 in table["num_anchors"].values: # 400 anchors
        a400_table = table[table["num_anchors"] == 400]
        best_dim = a400_table.loc[a400_table["ba_mean"].idxmax(), "dim"] # Use onlu the best dim mean BA
        top_ba = df[(df["num_anchors"] == 400) & (df["dim"] == best_dim)]
        if has_rmsd:
            top_ba = top_ba[top_ba["tissue"].notna()]
        top_vals = top_ba.groupby("seed")["ba"].mean() if "seed" in top_ba.columns else top_ba["ba"]
        diff_ba = top_vals.mean() - benchmark_ba
        t_ceiling, p_ceiling = stats.ttest_1samp(top_vals, benchmark_ba) # One-sample t-test against the target's ceiling
        print(f"{source_label} Full Transform BA@400 ({best_dim} dim) vs {target_label} native ceiling ({benchmark_ba:.4f}): diff={diff_ba:+.4f}, t={t_ceiling:.3f}, p={p_ceiling:.3g} (n={len(top_vals)})")
        table.loc[table["dim"] == best_dim, "FullTransform@400_vs_TargetNative_diff"] = diff_ba
        table.loc[table["dim"] == best_dim, "FullTransform@400_vs_TargetNative_t"] = t_ceiling
        table.loc[table["dim"] == best_dim, "FullTransform@400_vs_TargetNative_p"] = p_ceiling

        if mean_ceiling is not None: # Test against the mean (rather than max) across seeds
            diff_ba_mean = top_vals.mean() - mean_ceiling
            t_mean, p_mean = stats.ttest_1samp(top_vals, mean_ceiling)
            print(f"{source_label} Full Transform BA@400 ({best_dim} dim) vs {target_label} native mean ({mean_ceiling:.4f}): diff={diff_ba_mean:+.4f}, t={t_mean:.3f}, p={p_mean:.3g} (n={len(top_vals)})")
            table.loc[table["dim"] == best_dim, "FullTransform@400_vs_TargetNativeMean_diff"] = diff_ba_mean
            table.loc[table["dim"] == best_dim, "FullTransform@400_vs_TargetNativeMean_t"] = t_mean
            table.loc[table["dim"] == best_dim, "FullTransform@400_vs_TargetNativeMean_p"] = p_mean

        if source_ceiling is not None: # Test against the source's own ceiling
            diff_ba_s = top_vals.mean() - source_ceiling
            t_ceiling_s, p_ceiling_s = stats.ttest_1samp(top_vals, source_ceiling)
            print(f"{source_label} Full Transform BA@400 ({best_dim} dim) vs {source_label} native ceiling ({source_ceiling:.4f}): diff={diff_ba_s:+.4f}, t={t_ceiling_s:.3f}, p={p_ceiling_s:.3g} (n={len(top_vals)})")
            table.loc[table["dim"] == best_dim, "FullTransform@400_vs_SourceNative_diff"] = diff_ba_s
            table.loc[table["dim"] == best_dim, "FullTransform@400_vs_SourceNative_t"] = t_ceiling_s
            table.loc[table["dim"] == best_dim, "FullTransform@400_vs_SourceNative_p"] = p_ceiling_s

        if has_embedded: # No-decode metric, same best_dim, reported alongside (not folded into the table above)
            emb_pair_df = df[(df["num_anchors"] == 400) & (df["dim"] == best_dim)]
            if "seed" in emb_pair_df.columns:
                emb_pair_df = emb_pair_df.groupby("seed")[["ba", "ba_embedded"]].mean()
            top_emb_vals = emb_pair_df["ba_embedded"]
            target_emb_ceiling = benchmark_ba_embedded.get(str(best_dim)) if benchmark_ba_embedded else None
            target_emb_ceiling_str = f", {target_label} embedded ceiling: {target_emb_ceiling:.4f}" if target_emb_ceiling is not None else ""
            print(f"{source_label} No Decode BA@400 ({best_dim} dim): {top_emb_vals.mean():.4f} ± {top_emb_vals.sem():.4f}{target_emb_ceiling_str}")
            table.loc[table["dim"] == best_dim, "NoDecode@400_mean"] = top_emb_vals.mean()
            table.loc[table["dim"] == best_dim, "NoDecode@400_se"] = top_emb_vals.sem()
            if target_emb_ceiling is not None:
                table.loc[table["dim"] == best_dim, "TargetEmbeddedCeiling"] = target_emb_ceiling

            # No Decode vs Full Transform: paired by seed
            diff_nodecode = (emb_pair_df["ba_embedded"] - emb_pair_df["ba"]).mean()
            t_nodecode, p_nodecode = stats.ttest_rel(emb_pair_df["ba_embedded"], emb_pair_df["ba"])
            print(f"{source_label} No Decode vs {source_label} Full Transform BA@400 ({best_dim} dim): diff={diff_nodecode:+.4f}, t={t_nodecode:.3f}, p={p_nodecode:.3g} (n={len(emb_pair_df)}, paired)")
            table.loc[table["dim"] == best_dim, "NoDecode@400_vs_FullTransform_diff"] = diff_nodecode
            table.loc[table["dim"] == best_dim, "NoDecode@400_vs_FullTransform_t"] = t_nodecode
            table.loc[table["dim"] == best_dim, "NoDecode@400_vs_FullTransform_p"] = p_nodecode

            # No Decode vs native ceilings
            diff_emb_ceiling = top_emb_vals.mean() - benchmark_ba
            t_emb_ceiling, p_emb_ceiling = stats.ttest_1samp(top_emb_vals, benchmark_ba)
            print(f"{source_label} No Decode BA@400 ({best_dim} dim) vs {target_label} native ceiling ({benchmark_ba:.4f}): diff={diff_emb_ceiling:+.4f}, t={t_emb_ceiling:.3f}, p={p_emb_ceiling:.3g} (n={len(top_emb_vals)})")
            table.loc[table["dim"] == best_dim, "NoDecode@400_vs_TargetNative_diff"] = diff_emb_ceiling
            table.loc[table["dim"] == best_dim, "NoDecode@400_vs_TargetNative_t"] = t_emb_ceiling
            table.loc[table["dim"] == best_dim, "NoDecode@400_vs_TargetNative_p"] = p_emb_ceiling

            if source_ceiling is not None:
                diff_emb_ceiling_s = top_emb_vals.mean() - source_ceiling
                t_emb_ceiling_s, p_emb_ceiling_s = stats.ttest_1samp(top_emb_vals, source_ceiling)
                print(f"{source_label} No Decode BA@400 ({best_dim} dim) vs {source_label} native ceiling ({source_ceiling:.4f}): diff={diff_emb_ceiling_s:+.4f}, t={t_emb_ceiling_s:.3f}, p={p_emb_ceiling_s:.3g} (n={len(top_emb_vals)})")
                table.loc[table["dim"] == best_dim, "NoDecode@400_vs_SourceNative_diff"] = diff_emb_ceiling_s
                table.loc[table["dim"] == best_dim, "NoDecode@400_vs_SourceNative_t"] = t_emb_ceiling_s
                table.loc[table["dim"] == best_dim, "NoDecode@400_vs_SourceNative_p"] = p_emb_ceiling_s

            if source_ceiling_embedded is not None: # No Decode against within-cohort embedded ceiling
                source_emb_ceiling = source_ceiling_embedded.get(str(best_dim))
                if source_emb_ceiling is not None:
                    diff_emb_ceiling_se = top_emb_vals.mean() - source_emb_ceiling
                    t_emb_ceiling_se, p_emb_ceiling_se = stats.ttest_1samp(top_emb_vals, source_emb_ceiling)
                    print(f"{source_label} No Decode BA@400 ({best_dim} dim) vs {source_label} embedded ceiling ({source_emb_ceiling:.4f}): diff={diff_emb_ceiling_se:+.4f}, t={t_emb_ceiling_se:.3f}, p={p_emb_ceiling_se:.3g} (n={len(top_emb_vals)})")
                    table.loc[table["dim"] == best_dim, "NoDecode@400_vs_SourceEmbedded_diff"] = diff_emb_ceiling_se
                    table.loc[table["dim"] == best_dim, "NoDecode@400_vs_SourceEmbedded_t"] = t_emb_ceiling_se
                    table.loc[table["dim"] == best_dim, "NoDecode@400_vs_SourceEmbedded_p"] = p_emb_ceiling_se

    if savestats:
        if statpath is None:
            statpath = f"../results/reported_stats/{os.path.basename(jsonpath).removesuffix('.json')}_stats_by_anchor.tsv"
        os.makedirs(os.path.dirname(statpath), exist_ok=True)
        table.to_csv(statpath, sep="\t", index=False)
    return table

def prepare_data_22(
        jsonpath: str = "../results/gene_split/tcga_genesplit_alignment_learning_curve.json",
        savestats: bool = False,
        statpath = None,
        report_dims = [64, 128, 256, 512, 768, 1024, 1280],
        report_anchors = (10, 400),
        source_ceiling: float = None,
        source_ceiling_embedded: dict = None):
    '''Prepares data for alignment learning curve plots by creating a df containing the mean BA for each dim by number of anchors and a df containing the overall mean BA by number of anchors. Reports BA (and RMSD, if this JSON's schema has it), see report_lcu_stats().'''
    acc_by_anchor, benchmark_ba, _, seed_benchmark_ba = load_learning_curve(jsonpath)
    if seed_benchmark_ba: # Ceiling is reported as the mean across seeds, not the max (avoids overstating the native benchmark off a lucky seed)
        benchmark_ba = np.mean(list(seed_benchmark_ba.values()))
    acc_by_anchor = acc_by_anchor[pd.to_numeric(acc_by_anchor['num_anchors'], errors="coerce").notna()]

    if 'seed' in acc_by_anchor.columns:
        acc_by_anchor = acc_by_anchor.groupby(['dim','num_anchors','seed'])['ba'].mean().reset_index()

    dim_mean_anchor = acc_by_anchor.groupby(['dim','num_anchors'])['ba'].agg(['mean','std','count']).reset_index()
    dim_mean_anchor['se'] = dim_mean_anchor['std'] / np.sqrt(dim_mean_anchor['count'])
    ovr_mean_anchor = acc_by_anchor.groupby(['num_anchors'])['ba'].agg(['mean','std','count']).reset_index()

    if savestats:
        if statpath is None:
            statpath = f"../benchmarking_stats/{os.path.basename(jsonpath).removesuffix('.json')}_accuracy_by_anchor.tsv"
        dim_mean_anchor.to_csv(statpath, sep="\t", index=False)

    report_lcu_stats(jsonpath, dims=report_dims, anchors=report_anchors, savestats=savestats, source_ceiling=source_ceiling, source_ceiling_embedded=source_ceiling_embedded)

    return dim_mean_anchor, ovr_mean_anchor, benchmark_ba

def create_figure(df, outfile = None, benchmark_ba: float = None, dim: int = None, anchors: int = None, ylim: list = [0.375, 0.75], title: str = None, plot_w: float = None, plot_h: float = None):
    '''Creates a subtype recognition by anchor count learning curve figure'''

    if "dim" not in df.columns:
        raise ValueError("Expects dim_mean_anchor, not ovr_mean_anchor.")

    opts = get_plot_options()
    plot_w = plot_w if plot_w is not None else 3.5
    plot_h = plot_h if plot_h is not None else 2.5
    margin = opts["ylabel_margin"]
    base_w, base_h = margin + plot_w, plot_h
    axes_box = (margin / base_w, 0.0, plot_w / base_w, 1.0)

    fig, ax = plt.subplots(figsize=(base_w, base_h))
    dims_sorted = sorted(df['dim'].unique())

    category10 = sns.color_palette("tab10", 10)
    del category10[7]  # drop grey
    dim_colors = dict(zip(dims_sorted, category10[:len(dims_sorted)]))

    for dimi, g in df.groupby('dim'):
        alpha = 0.7 if dim is None else (1.0 if dimi == dim else 0.4) # If dim is provided, we adjust alpha to highlight chosen model
        zorder = 4 if dimi == dim else 3 # Draw the highlighted dim on top of the others
        line = ax.plot(g['num_anchors'], g['mean'], marker='o', markersize=4, linewidth=1, alpha=alpha, markeredgewidth=0, color=dim_colors[dimi], zorder=zorder)
        ax.fill_between(g['num_anchors'], g['mean'] - g['se'], g['mean'] + g['se'], color=line[0].get_color(), alpha=alpha / 3, edgecolor='none', zorder=zorder)

    ceiling_line = None
    if benchmark_ba is not None:
        ceiling_line = ax.axhline(y=benchmark_ba, color="black", linewidth=1.5, linestyle="--", alpha=0.5, zorder=1, label="Native Baseline (Mean BA)")

    anchor_line = None
    if anchors is not None:
        anchor_line = ax.axvline(x=anchors, color="black", linewidth=1.5, linestyle=":", alpha=0.5, zorder=1, label=f"{anchors} Anchors")
        ax.annotate(str(anchors), xy=(anchors, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -7), textcoords="offset points", ha="center", va="top",
                    fontsize=plt.rcParams["xtick.labelsize"])

    dim_handles = [Line2D([0], [0], color=color, marker='o', markersize=4, linewidth=1, label=str(dimi)) for dimi, color in dim_colors.items()]
    extra_handles = [h for h in (ceiling_line, anchor_line) if h is not None]
    blank = Line2D([0], [0], color='none', label=' ')


    half = -(-len(dim_handles) // 2)  # ceil
    dim_col1, dim_col2 = dim_handles[:half], dim_handles[half:]
    dim_col2 = dim_col2 + [blank] * (half - len(dim_col2))
    extra_col = extra_handles + [blank] * (half - len(extra_handles))
    legend_handles = [blank] + dim_col1 + [blank] + dim_col2 + [blank] + extra_col
    dim_col2_start = 1 + len(dim_col1) + 1

    ax.set_xlabel("Anchors for Alignment")
    ax.set_ylabel("Subtype Recognition (BA)")
    if title is not None:
        ax.set_title(title)

    ax.set_axisbelow(True)
    ax.grid(color="lightgrey", alpha=0.5)
    ax.set_xticks(range(200, 1000, 100), minor=True)
    ax.grid(True, which='minor', axis='x', color='lightgrey', alpha=0.5)
    ax.set_ylim(ylim[0], ylim[1]) #0.75 if benchmark_ba is None else max(0.75, benchmark_ba + 0.05).. what?
    ax.set_xscale('log')
    x_min, x_max = df['num_anchors'].min(), df['num_anchors'].max()
    log_pad = (np.log10(x_max) - np.log10(x_min)) * 0.04 # Keeps off of plot edge
    ax.set_xlim(10 ** (np.log10(x_min) - log_pad), 10 ** (np.log10(x_max) + log_pad))
    ax.set_position(axes_box)
    set_ylabel_margin(ax, plot_w, side="left")

    leg = fig.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(0.0, -0.80),
                      bbox_transform=ax.transAxes, ncol=3, frameon=True, edgecolor="black", facecolor="white",
                      borderaxespad=0)

    pad_canvas_for_legend(fig, base_w, base_h)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    header_bbox = leg.legend_handles[0].get_window_extent(renderer)
    dim_col2_texts = leg.get_texts()[dim_col2_start:dim_col2_start + len(dim_handles[half:])]
    dim_col2_text_x1 = max(t.get_window_extent(renderer).x1 for t in dim_col2_texts)
    header_x = fig.transFigure.inverted().transform(((header_bbox.x0 + dim_col2_text_x1) / 2, 0))[0]
    header_y = fig.transFigure.inverted().transform((0, (header_bbox.y0 + header_bbox.y1) / 2))[1]
    fig.text(header_x, header_y, "Latent Dim", ha="center", va="center",
             fontsize=plt.rcParams["legend.fontsize"], fontweight="normal", color="black", zorder=leg.get_zorder() + 1)

    outfile_save(fig, outfile, bbox_inches=None)
    return fig

def main():
    args = get_args()
    source_ceiling = None
    source_ceiling_embedded = None
    if args.source_jsonpath is not None:
        _, source_ceiling, source_ceiling_embedded, _ = load_learning_curve(args.source_jsonpath)
    dim_mean_anchor, ovr_mean_anchor, benchmark_ba = prepare_data_22(jsonpath=args.jsonpath, savestats=args.savestats, source_ceiling=source_ceiling, source_ceiling_embedded=source_ceiling_embedded)
    df = dim_mean_anchor
    create_figure(df, outfile=args.outfile, benchmark_ba=benchmark_ba, dim=args.dim, anchors=args.anchors, ylim=args.ylim, title=args.title)

if __name__ == "__main__":
    main()
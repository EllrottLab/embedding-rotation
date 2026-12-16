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
from common import outfile_save, outfile_arg, pad_canvas_for_legend, get_plot_options, set_ylabel_margin, fmt_num, fmt_p, print_header, print_table

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from learning curve scripts, formats data, and creates alignment learning curve figure (for anchors in procrustes alignment)")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit_alignment_learning_curve.json", help="Path to the json files output from gene_split_curve.py (Ex: ../results/tcga_genesplit_alignment_learning_curve.json).")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="../figures/svgs/rotation_by_anchor_tcga_genesplit.svg", help="Path to save the figure (None -> No Save).")
    parser.add_argument("-d", "--dim", type=int, default=None, help="Latent dimension to focus plot on (default: None, no highlight).")
    parser.add_argument("-a", "--anchors", type=int, default=None, help="Anchor count to label on the focused dim's curve (requires --dim; default: None, no label).")
    parser.add_argument("-y", "--ylim", nargs=2, type=float, default=[0.375, 0.875], help="Y-axis limits as two floats, low high (default: 0.375 0.75).")
    parser.add_argument("-sj", "--source_jsonpath", type=str, default=None, help="Path to the OTHER direction's learning-curve JSON, used for stats. (default: None, matches gs learning curve).") # THIS IS AWFUL, BUT I CANT THINK OF A BETTER NAME RN
    parser.add_argument("--savestats", action="store_true", help="Save the stats output from prepare_data (default: No Save).")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: None, no title).")
    return parser.parse_args()

def load_learning_curve(jsonpath: str):
    '''Load a learning curve JSON into DataFrame with the benchmark_ba / benchmark_ba_nodecode / seed_benchmark_ba / seed_benchmark_ba_nodecode reference values (None if absent).
    The JSON's chance_ba (gene split only, None if absent) is attached as df.attrs["chance_ba"].
    JSON: {"benchmark_ba": float, "benchmark_ba_nodecode": {dim: float} (optional), "seed_benchmark_ba": {seed: float} (optional),
    "seed_benchmark_ba_nodecode": {dim: {seed: float}} (optional), "chance_ba": float (optional), "data": {dim: {seed or "no-seed": [records]}}}'''
    with open(jsonpath) as f:
        doc = json.load(f)
    data = doc.get("data", doc)
    benchmark_ba = doc.get("benchmark_ba")
    benchmark_ba_nodecode = doc.get("benchmark_ba_nodecode")
    seed_benchmark_ba = doc.get("seed_benchmark_ba")
    seed_benchmark_ba_nodecode = doc.get("seed_benchmark_ba_nodecode")
    rows = []
    for dim_val in data.values():
        for records in dim_val.values():
            rows.extend(records)
    df = pd.DataFrame(rows)
    df.attrs["chance_ba"] = doc.get("chance_ba")
    return df, benchmark_ba, benchmark_ba_nodecode, seed_benchmark_ba, seed_benchmark_ba_nodecode

def run_label(jsonpath: str):
    '''Output file label from the learning curve JSON name (Ex: tcga_to_meta_alignment_learning_curve_brca.json -> tcga_to_meta_brca).'''
    return os.path.basename(jsonpath).removesuffix(".json").replace("_alignment_learning_curve", "")

def seed_values(seed_dict, seeds):
    '''Per-seed reference values from a {seed: value} JSON dict (str keys), ordered to match seeds (int) for tests paired by seed.'''
    return pd.Series({int(k): v for k, v in seed_dict.items()}).loc[seeds]

def paired_test(comparison, label, vals, ref_vals, dim):
    '''Paired t-test by seed (vals vs. ref_vals). Returns it as one row of the tests table (label = "A - B" contrast for printing).'''
    diffs = vals - ref_vals
    t_stat, p_val = stats.ttest_rel(vals, ref_vals)
    cohen_d = diffs.mean() / diffs.std(ddof=1)
    return {"comparison": comparison, "contrast": label, "dim": dim, "n": len(diffs), "mean": vals.mean(), "reference_mean": ref_vals.mean(),
            "diff": diffs.mean(), "diff_se": diffs.sem(), "t": t_stat, "p": p_val, "cohen_d": cohen_d}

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
        source_seed_benchmark_ba: dict = None,
        source_seed_benchmark_ba_nodecode: dict = None):
    '''Reports BA (and RMSD, if present) at fixed anchor counts vs. ceiling baseline BA, one row per dim.
    If the JSON also has a no-decode ("ba_nodecode") metric, reports that curve and this file's own
    (dim-dependent) embedded ceiling alongside the full-transform ("ba") metric.
    Ceiling tests are paired by seed, as each seed's ceiling uses that seed's classifiers.
            source_seed_benchmark_ba: optional source cohort per-seed native ceiling ({seed: ba}, seed_benchmark_ba
                from the source direction's own JSON) to test the top dim's BA@400 against.
            source_seed_benchmark_ba_nodecode: optional source cohort per-seed embedded ceiling ({dim: {seed: ba}},
                seed_benchmark_ba_nodecode from the source direction's own JSON) to test No Decode BA@400 against.'''

    df, benchmark_ba, benchmark_ba_nodecode, seed_benchmark_ba, seed_benchmark_ba_nodecode = load_learning_curve(jsonpath) # benchmark_ba is stored as the mean across seeds
    mean_ceiling_se = np.std(list(seed_benchmark_ba.values()), ddof=1) / np.sqrt(len(seed_benchmark_ba)) if seed_benchmark_ba else None
    has_rmsd = "tissue" in df.columns and "rmsd" in df.columns
    has_nodecode = "ba_nodecode" in df.columns and df["ba_nodecode"].notna().any()
    has_all_holdout = (df["num_anchors"] == "all_holdout").any()
    dims = [d for d in dims if d in df["dim"].unique()]

    direction_str = os.path.basename(jsonpath).split("_alignment_learning_curve")[0]
    if "_to_" in direction_str:
        source_label, target_label = (p.upper() for p in direction_str.split("_to_"))
    else:
        source_label, target_label = "Source", "Target"

    metrics_str = "RMSD/BA" if has_rmsd else "BA"
    print_header(f"{direction_str}  alignment learning curve, {metrics_str} by anchor count", unit="seed", n=len(seed_benchmark_ba), spread="SE")
    print_table(["reference", "mean", "SE"], [[f"{target_label} native ceiling BA", fmt_num(benchmark_ba), fmt_num(mean_ceiling_se)]])
    header = ["dim"]
    for a in anchors:
        if has_rmsd:
            header += [f"RMSD@{a}", "SE"]
        header += [f"BA@{a}", "SE"]
    if has_rmsd:
        header += ["RMSD@all", "SE"]

    dim_tables = []
    dim_rows = []
    for dim in dims:
        ba_df = df[pd.to_numeric(df["num_anchors"], errors="coerce").notna() & (df["dim"] == dim)]
        if has_rmsd:
            ba_df = ba_df[ba_df["tissue"].notna()]
        ba_ovr = get_mean_se(ba_df, "ba")
        dim_table = ba_ovr.rename(columns={"mean": "ba_mean", "std": "ba_std", "count": "ba_n", "se": "ba_se"})

        if has_rmsd:
            rmsd_df = df[pd.to_numeric(df["num_anchors"], errors="coerce").notna() & df["tissue"].isna() & (df["dim"] == dim)]
            rmsd_ovr = get_mean_se(rmsd_df, "rmsd")
            dim_table = dim_table.merge(rmsd_ovr.rename(columns={"mean": "rmsd_mean", "std": "rmsd_std", "count": "rmsd_n", "se": "rmsd_se"}), on="num_anchors")

            rmsd_ceiling = df[(df["num_anchors"] == "all") & (df["dim"] == dim)].dropna(subset=["rmsd"])
            rmsd_ceiling_by_seed = rmsd_ceiling.groupby("seed")["rmsd"].mean()
            rmsd_ceiling_mean = rmsd_ceiling_by_seed.mean()
            rmsd_ceiling_se = rmsd_ceiling_by_seed.std() / np.sqrt(len(rmsd_ceiling_by_seed))
            dim_table["rmsd_ceiling_mean"] = rmsd_ceiling_mean
            dim_table["rmsd_ceiling_se"] = rmsd_ceiling_se

        if has_nodecode: # No-decode curve and this file's own (dim-dependent) embedded ceiling, saved alongside the full transform
            emb_ovr = get_mean_se(ba_df, "ba_nodecode")
            dim_table = dim_table.merge(emb_ovr.rename(columns={"mean": "ba_embedding_mean", "std": "ba_embedding_std", "count": "ba_embedding_n", "se": "ba_embedding_se"}), on="num_anchors")
            dim_table["ba_embedding_ceiling"] = benchmark_ba_nodecode.get(str(dim)) if benchmark_ba_nodecode else None

        if has_all_holdout: # Holdout ceiling: each fold's whole training pool as anchors, scored on that fold's test set
            holdout_ba = df[(df["num_anchors"] == "all_holdout") & (df["dim"] == dim)].dropna(subset=["ba"])
            holdout_ba_by_seed = holdout_ba.groupby("seed")["ba"].mean()
            dim_table["ba_all_holdout_mean"] = holdout_ba_by_seed.mean()
            dim_table["ba_all_holdout_se"] = holdout_ba_by_seed.std() / np.sqrt(len(holdout_ba_by_seed))

        if df.attrs["chance_ba"] is not None:
            dim_table["chance_ba"] = df.attrs["chance_ba"]

        row = [dim]
        for a in anchors:
            r = dim_table[dim_table.num_anchors == a].iloc[0]
            if has_rmsd:
                row += [fmt_num(r["rmsd_mean"]), fmt_num(r["rmsd_se"])]
            row += [fmt_num(r["ba_mean"]), fmt_num(r["ba_se"])]
        if has_rmsd:
            row += [fmt_num(rmsd_ceiling_mean), fmt_num(rmsd_ceiling_se)]
        dim_rows.append(row)

        dim_table.insert(0, "dim", dim)
        dim_tables.append(dim_table)
    print_table(header, dim_rows)

    table = pd.concat(dim_tables, ignore_index=True)

    test_rows = [] # One row per comparison, all paired by seed (each seed's ceiling uses that seed's classifiers)
    if 400 in table["num_anchors"].values: # 400 anchors
        a400_table = table[table["num_anchors"] == 400]
        best_dim = a400_table.loc[a400_table["ba_mean"].idxmax(), "dim"] # Use onlu the best dim mean BA
        top_ba = df[(df["num_anchors"] == 400) & (df["dim"] == best_dim)]
        if has_rmsd:
            top_ba = top_ba[top_ba["tissue"].notna()]
        top_vals = top_ba.groupby("seed")["ba"].mean() if "seed" in top_ba.columns else top_ba["ba"]
        estimate_rows = [[f"{source_label} input-space transform BA", fmt_num(top_vals.mean()), fmt_num(top_vals.sem())]]
        target_native = seed_values(seed_benchmark_ba, top_vals.index)
        test_rows.append(paired_test("input_vs_target_native", f"{source_label} input-space transform - {target_label} native ceiling", top_vals, target_native, best_dim))

        if source_seed_benchmark_ba is not None: # Test against the source's own per-seed ceiling
            source_native = seed_values(source_seed_benchmark_ba, top_vals.index)
            test_rows.append(paired_test("input_vs_source_native", f"{source_label} input-space transform - {source_label} native ceiling", top_vals, source_native, best_dim))

        if seed_benchmark_ba_nodecode is not None: # Full transform against the target's per-seed embedded ceiling
            target_seed_emb_ceiling = seed_benchmark_ba_nodecode.get(str(best_dim))
            if target_seed_emb_ceiling is not None:
                target_emb_ceiling_vals = seed_values(target_seed_emb_ceiling, top_vals.index)
                test_rows.append(paired_test("input_vs_target_embedding", f"{source_label} input-space transform - {target_label} embedded ceiling", top_vals, target_emb_ceiling_vals, best_dim))

        if source_seed_benchmark_ba_nodecode is not None: # Full transform against within-cohort per-seed embedded ceiling
            source_seed_emb_ceiling = source_seed_benchmark_ba_nodecode.get(str(best_dim))
            if source_seed_emb_ceiling is not None:
                source_emb_ceiling = seed_values(source_seed_emb_ceiling, top_vals.index)
                test_rows.append(paired_test("input_vs_source_embedding", f"{source_label} input-space transform - {source_label} embedded ceiling", top_vals, source_emb_ceiling, best_dim))

        if has_nodecode: # No-decode metric, same best_dim
            emb_pair_df = df[(df["num_anchors"] == 400) & (df["dim"] == best_dim)]
            if "seed" in emb_pair_df.columns:
                emb_pair_df = emb_pair_df.groupby("seed")[["ba", "ba_nodecode"]].mean()
            top_emb_vals = emb_pair_df["ba_nodecode"]
            target_emb_ceiling = benchmark_ba_nodecode.get(str(best_dim)) if benchmark_ba_nodecode else None
            estimate_rows.append([f"{source_label} embedding-space transform BA", fmt_num(top_emb_vals.mean()), fmt_num(top_emb_vals.sem())])
            if target_emb_ceiling is not None:
                target_emb_seed_vals = list(seed_benchmark_ba_nodecode[str(best_dim)].values())
                target_emb_ceiling_se = np.std(target_emb_seed_vals, ddof=1) / np.sqrt(len(target_emb_seed_vals))
                estimate_rows.append([f"{target_label} embedded ceiling BA", fmt_num(target_emb_ceiling), fmt_num(target_emb_ceiling_se)])
            test_rows.append(paired_test("embedding_vs_input", f"{source_label} embedding-space transform - {source_label} input-space transform", emb_pair_df["ba_nodecode"], emb_pair_df["ba"], best_dim))

            target_native_emb = seed_values(seed_benchmark_ba, top_emb_vals.index)
            test_rows.append(paired_test("embedding_vs_target_native", f"{source_label} embedding-space transform - {target_label} native ceiling", top_emb_vals, target_native_emb, best_dim))

            if source_seed_benchmark_ba is not None:
                source_native_emb = seed_values(source_seed_benchmark_ba, top_emb_vals.index)
                test_rows.append(paired_test("embedding_vs_source_native", f"{source_label} embedding-space transform - {source_label} native ceiling", top_emb_vals, source_native_emb, best_dim))

            if seed_benchmark_ba_nodecode is not None: # No Decode against the target's per-seed embedded ceiling
                target_seed_emb_ceiling = seed_benchmark_ba_nodecode.get(str(best_dim))
                if target_seed_emb_ceiling is not None:
                    target_emb_ceiling_vals = seed_values(target_seed_emb_ceiling, top_emb_vals.index)
                    test_rows.append(paired_test("embedding_vs_target_embedding", f"{source_label} embedding-space transform - {target_label} embedded ceiling", top_emb_vals, target_emb_ceiling_vals, best_dim))

            if source_seed_benchmark_ba_nodecode is not None: # No Decode against within-cohort per-seed embedded ceiling
                source_seed_emb_ceiling = source_seed_benchmark_ba_nodecode.get(str(best_dim))
                if source_seed_emb_ceiling is not None:
                    source_emb_ceiling = seed_values(source_seed_emb_ceiling, top_emb_vals.index)
                    test_rows.append(paired_test("embedding_vs_source_embedding", f"{source_label} embedding-space transform - {source_label} embedded ceiling", top_emb_vals, source_emb_ceiling, best_dim))

        print_table([f"dim {best_dim}, 400 anchors", "mean", "SE"], estimate_rows)
        print("tests: paired t by seed, uncorrected")
        print_table(["contrast", "reference", "diff", "SE", "t", "df", "p", "d"],
                    [[r["contrast"], fmt_num(r["reference_mean"]), fmt_num(r["diff"], signed=True), fmt_num(r["diff_se"]),
                      f"{r['t']:.2f}", r["n"] - 1, fmt_p(r["p"]), f"{r['cohen_d']:.2f}"] for r in test_rows])

    if savestats:
        label = run_label(jsonpath)
        if statpath is None:
            statpath = f"../results/reported_stats/rotation_by_anchor_{label}_summary.tsv"
        os.makedirs(os.path.dirname(statpath), exist_ok=True)
        table.to_csv(statpath, sep="\t", index=False)
        print(f"Saved {statpath}")
        if test_rows:
            tests_path = os.path.join(os.path.dirname(statpath), f"rotation_by_anchor_{label}_tests.tsv")
            pd.DataFrame(test_rows).to_csv(tests_path, sep="\t", index=False)
            print(f"Saved {tests_path}")
    return table

def prepare_data(
        jsonpath: str = "../results/gene_split/tcga_genesplit_alignment_learning_curve.json",
        savestats: bool = False,
        statpath = None,
        report_dims = [64, 128, 256, 512, 768, 1024, 1280],
        report_anchors = (10, 400),
        source_seed_benchmark_ba: dict = None,
        source_seed_benchmark_ba_nodecode: dict = None):
    '''Prepares data for alignment learning curve plots by creating a df containing the mean BA for each dim by number of anchors and a df containing the overall mean BA by number of anchors. Reports BA (and RMSD, if this JSON's schema has it), see report_lcu_stats().'''
    acc_by_anchor, benchmark_ba, _, _, _ = load_learning_curve(jsonpath) # benchmark_ba is stored as the mean across seeds
    acc_by_anchor = acc_by_anchor[pd.to_numeric(acc_by_anchor['num_anchors'], errors="coerce").notna()]

    if 'seed' in acc_by_anchor.columns:
        acc_by_anchor = acc_by_anchor.groupby(['dim','num_anchors','seed'])['ba'].mean().reset_index()

    dim_mean_anchor = acc_by_anchor.groupby(['dim','num_anchors'])['ba'].agg(['mean','std','count']).reset_index()
    dim_mean_anchor = dim_mean_anchor.rename(columns={'mean': 'ba_mean', 'std': 'ba_std', 'count': 'ba_n'})
    dim_mean_anchor['ba_se'] = dim_mean_anchor['ba_std'] / np.sqrt(dim_mean_anchor['ba_n'])
    ovr_mean_anchor = acc_by_anchor.groupby(['num_anchors'])['ba'].agg(['mean','std','count']).reset_index()

    if savestats:
        if statpath is None:
            statpath = f"../benchmarking_stats/rotation_by_anchor_{run_label(jsonpath)}_stats.tsv"
        dim_mean_anchor.to_csv(statpath, sep="\t", index=False)
        print(f"Saved {statpath}")

    report_lcu_stats(jsonpath, dims=report_dims, anchors=report_anchors, savestats=savestats, source_seed_benchmark_ba=source_seed_benchmark_ba, source_seed_benchmark_ba_nodecode=source_seed_benchmark_ba_nodecode)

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
        line = ax.plot(g['num_anchors'], g['ba_mean'], marker='o', markersize=4, linewidth=1, alpha=alpha, markeredgewidth=0, color=dim_colors[dimi], zorder=zorder)
        ax.fill_between(g['num_anchors'], g['ba_mean'] - g['ba_se'], g['ba_mean'] + g['ba_se'], color=line[0].get_color(), alpha=alpha / 3, edgecolor='none', zorder=zorder)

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
    dim_col2_text_x1 = max((t.get_window_extent(renderer).x1 for t in dim_col2_texts), default=header_bbox.x1) # Single dim: no second column
    header_x = fig.transFigure.inverted().transform(((header_bbox.x0 + dim_col2_text_x1) / 2, 0))[0]
    header_y = fig.transFigure.inverted().transform((0, (header_bbox.y0 + header_bbox.y1) / 2))[1]
    fig.text(header_x, header_y, "Latent Dim", ha="center", va="center",
             fontsize=plt.rcParams["legend.fontsize"], fontweight="normal", color="black", zorder=leg.get_zorder() + 1)

    outfile_save(fig, outfile, bbox_inches=None)
    return fig

def main():
    args = get_args()
    source_seed_benchmark_ba = None
    source_seed_benchmark_ba_nodecode = None
    if args.source_jsonpath is not None:
        _, _, _, source_seed_benchmark_ba, source_seed_benchmark_ba_nodecode = load_learning_curve(args.source_jsonpath)
    dim_mean_anchor, ovr_mean_anchor, benchmark_ba = prepare_data(jsonpath=args.jsonpath, savestats=args.savestats, source_seed_benchmark_ba=source_seed_benchmark_ba, source_seed_benchmark_ba_nodecode=source_seed_benchmark_ba_nodecode)
    df = dim_mean_anchor
    create_figure(df, outfile=args.outfile, benchmark_ba=benchmark_ba, dim=args.dim, anchors=args.anchors, ylim=args.ylim, title=args.title)

if __name__ == "__main__":
    main()
#!/usr/bin/env python

import argparse
import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.transforms import blended_transform_factory, offset_copy
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from matplotlib import colormaps
sys.path.append(os.path.abspath(".."))
from common import load_tcga_types, json_to_df, outfile_save, get_plot_options, set_ylabel_margin, fmt_num, fmt_p, print_header, print_table
import matplotlib.pyplot as plt
import urllib.request

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from Figure_1_pancan_performance.py, formats data, and creates transform RMSD and BA relative to baseline by cancer type plot.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Latent dimension to evaluate, matching benchmarking_figures.ipynb's best_dim (Ex: 1024).")
    parser.add_argument("-r", "--resultsdir", type=str, default="../results/gene_split/", help="Directory containing json and tsv result files (Ex: ../results).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig23_rmsd_recognition_by_cancer.svg", help="Path to save the figure (default: None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()

def prepare_data_23(
        dim:int = 1024,
        resultsdir:str = "../results/gene_split",
        jsonbase:str = "tcga_genesplit",
        tsvbase:str = "tcga_genesplit_rmsd",
        savestats:bool = False,
        rmsd_sort_col:str = "transform_rmsd",
        load_set2comp:bool = True,
        aggregate_seed:bool = True):
    '''
    Prepares data for transform RMSD and BA relative to baseline by cancer type plot. Returns a DataFrame of per-tissue delta metric and RMSD across dim.
        - resultsdir: Directory containing JSON and TSV outputs from Figure_1_pancan_performance.py
        - savestats: Save stats DataFrame as TSV (default: False)
        - aggregate_seed: Collapse F1 and RMSD down to one row per tissue, seed, dim before merging (default: True). 
            When False, both keep their raw rows and are stacked rather than joined (different natural units and row-joining them would cross-product).
    '''
    all_dfs = []
    all_dfs_set2comp = []
    all_rmsd_dfs = []

    df = json_to_df(f"{resultsdir}/{jsonbase}.{dim}.json")
    df["dim"] = dim
    all_dfs.append(df)

    if load_set2comp:
        df_s2c = json_to_df(f"{resultsdir}/{jsonbase}_set2comp.{dim}.json")
        df_s2c["dim"] = dim
        all_dfs_set2comp.append(df_s2c)

    rmsd_df = pd.read_csv(f"{resultsdir}/{tsvbase}.{dim}.tsv", sep="\t", index_col=0)
    rmsd_df["dim"] = dim
    all_rmsd_dfs.append(rmsd_df)

    def compute_delta(all_dfs_list):
        all_dfs_concat = pd.concat(all_dfs_list)

        test_cols = [c for c in all_dfs_concat.columns if "test_per_class_" in c and "transfer" not in c and c.endswith("_f1")]
        transfer_cols = [c for c in all_dfs_concat.columns if "transfer_test_per_class_" in c and c.endswith("_f1")]

        # per_class_* columns are aggregated by tissue (common.tissue_aggregated_stats), so each row's only populated label is its own tissue
        test_long = all_dfs_concat.melt(
            id_vars=["seed", "fold", "dim", "tissue"],
            value_vars=test_cols,
            var_name="label_tissue",
            value_name="test")

        transfer_long = all_dfs_concat.melt(
            id_vars=["seed", "fold", "dim", "tissue"],
            value_vars=transfer_cols,
            var_name="label_tissue",
            value_name="transfer")

        test_long["label_tissue"] = test_long["label_tissue"].str.replace("test_per_class_", "").str.replace("_f1", "")
        test_long = test_long[test_long["label_tissue"] == test_long["tissue"]][["seed", "fold", "dim", "tissue", "test"]]
        transfer_long["label_tissue"] = transfer_long["label_tissue"].str.replace("transfer_test_per_class_", "").str.replace("_f1", "")
        transfer_long = transfer_long[transfer_long["label_tissue"] == transfer_long["tissue"]][["seed", "fold", "dim", "tissue", "transfer"]]

        merged = test_long.merge(transfer_long, on=["seed", "fold", "dim", "tissue"], how="inner")
        merged["delta"] = merged["transfer"] - merged["test"]

        if aggregate_seed:
            return merged.groupby(["tissue", "seed", "dim"])[["test", "transfer", "delta"]].mean().reset_index()
        return merged[["tissue", "seed", "dim", "fold", "test", "transfer", "delta"]]

    join_keys = ["tissue", "seed", "dim"] if aggregate_seed else ["tissue", "seed", "dim", "fold"]
    latentstats_long = compute_delta(all_dfs).rename(columns={"test": "test_standard", "transfer": "transfer_standard", "delta": "delta_standard"})

    raw_concat = pd.concat(all_dfs)
    ba_cols = [c for c in ["test_ba", "transfer_test_ba"] if c in raw_concat.columns]

    if ba_cols:
        ba_keys = ["tissue", "seed", "dim"] if aggregate_seed else ["tissue", "seed", "dim", "fold"]
        ba_summary = raw_concat.groupby(ba_keys)[ba_cols].mean().reset_index() if aggregate_seed else raw_concat[ba_keys + ba_cols]
        latentstats_long = latentstats_long.merge(ba_summary, on=ba_keys, how="left")
        latentstats_long["delta_ba"] = latentstats_long["transfer_test_ba"] - latentstats_long["test_ba"]

    if load_set2comp:
        latentstats_set2comp = compute_delta(all_dfs_set2comp)[join_keys + ["delta"]].rename(columns={"delta": "delta_set2comp"})
        latentstats_long = latentstats_long.merge(latentstats_set2comp, on=join_keys, how="left")

        raw_concat_s2c = pd.concat(all_dfs_set2comp)
        ba_cols_s2c = [c for c in ["test_ba", "transfer_test_ba"] if c in raw_concat_s2c.columns]
        if ba_cols_s2c:
            ba_keys_s2c = ["tissue", "seed", "dim"] if aggregate_seed else ["tissue", "seed", "dim", "fold"]
            ba_summary_s2c = raw_concat_s2c.groupby(ba_keys_s2c)[ba_cols_s2c].mean().reset_index() if aggregate_seed else raw_concat_s2c[ba_keys_s2c + ba_cols_s2c]
            ba_summary_s2c = ba_summary_s2c.rename(columns={c: f"{c}_set2comp" for c in ba_cols_s2c})
            latentstats_long = latentstats_long.merge(ba_summary_s2c, on=ba_keys_s2c, how="left")
            latentstats_long["delta_ba_set2comp"] = latentstats_long["transfer_test_ba_set2comp"] - latentstats_long["test_ba_set2comp"]

    rmsd_df = pd.concat(all_rmsd_dfs)
    rmsd_df.set_index("sample", inplace=True)
    tcga_types = load_tcga_types()
    pancan_samples = tcga_types.index.intersection(rmsd_df.index)
    rmsd_pancan = rmsd_df.loc[rmsd_df.index.isin(pancan_samples)]
    rmsd_pancan_with_tissue = rmsd_pancan.copy()
    rmsd_pancan_with_tissue["tissue"] = rmsd_pancan_with_tissue.index.map(tcga_types.map(lambda x: x.split("_")[0]))
    rmsd_pancan_with_tissue["seed"] = rmsd_pancan_with_tissue["seed"].astype(str)
    rmsd_cols = [col for col in rmsd_pancan_with_tissue.columns if "rmsd" in col]

    if aggregate_seed:
        rmsd_pancan_with_tissue = rmsd_pancan_with_tissue.groupby(['tissue','seed','dim'])[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean())).reset_index()
    if aggregate_seed:
        stats_long = latentstats_long.merge(rmsd_pancan_with_tissue, on=["seed", "dim", "tissue"], how="inner").sort_values([rmsd_sort_col], ascending=True).reset_index(drop=True)
    else:
        stats_long = pd.concat([latentstats_long, rmsd_pancan_with_tissue.reset_index(drop=True)], axis=0, ignore_index=True, sort=False)
    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        stats_long.to_csv("../benchmarking_stats/fig23_rmsd_recognition_by_cancer_stats.tsv", sep="\t", index=False)
        print("Saved ../benchmarking_stats/fig23_rmsd_recognition_by_cancer_stats.tsv")

    return stats_long

def test_23_global(stats_long: pd.DataFrame, savestats=False):
    '''Significance test per seed (not per tissue) as Procrustes rotation is computed once per (seed, fold). Tissue is not independent for rotation. df: stats_long from prepare_data_23'''
    seed_overall = stats_long.groupby("seed")[["delta_ba", "delta_ba_set2comp", "test_ba", "test_ba_set2comp", "recon_rmsd_target"]].mean()
    rot_diffs = seed_overall["delta_ba"] - seed_overall["delta_ba_set2comp"]
    t_rot, p_rot = stats.ttest_rel(seed_overall["delta_ba"], seed_overall["delta_ba_set2comp"])
    t_base, p_base = stats.ttest_1samp(seed_overall["delta_ba"], 0)

    results = {
        "rotation_vs_reconstruction": {
            "delta_ba_mean": seed_overall["delta_ba"].mean(), "delta_ba_se": seed_overall["delta_ba"].sem(),
            "delta_ba_set2comp_mean": seed_overall["delta_ba_set2comp"].mean(), "delta_ba_set2comp_se": seed_overall["delta_ba_set2comp"].sem(),
            "diff": rot_diffs.mean(), "diff_se": rot_diffs.sem(), "t": t_rot, "p": p_rot,
            "cohen_d": rot_diffs.mean() / rot_diffs.std(ddof=1), "n": len(seed_overall)},
        "transform_vs_baseline": {
            "delta_ba_mean": seed_overall["delta_ba"].mean(), "delta_ba_se": seed_overall["delta_ba"].sem(),
            "diff": seed_overall["delta_ba"].mean(), "diff_se": seed_overall["delta_ba"].sem(), "t": t_base, "p": p_base,
            "cohen_d": seed_overall["delta_ba"].mean() / seed_overall["delta_ba"].std(ddof=1), "n": len(seed_overall)},
        "ceiling": {
            "test_ba_mean": seed_overall["test_ba"].mean(), "test_ba_se": seed_overall["test_ba"].sem(),
            "test_ba_set2comp_mean": seed_overall["test_ba_set2comp"].mean(), "test_ba_set2comp_se": seed_overall["test_ba_set2comp"].sem()},
        "baseline_rmsd": { # Reconstruction-error line in the figure (target set decoded vs raw)
            "mean": seed_overall["recon_rmsd_target"].mean(), "se": seed_overall["recon_rmsd_target"].sem()}}

    test_keys = ["rotation_vs_reconstruction", "transform_vs_baseline"]
    _, p_corrected, _, _ = multipletests([results[k]["p"] for k in test_keys], method="holm")
    for k, p_adj in zip(test_keys, p_corrected):
        results[k]["p_holm"] = p_adj

    c = results["ceiling"]
    r = results["rotation_vs_reconstruction"]
    ceiling = c["test_ba_mean"]
    print_header("fig23  global significance, transform ΔBA", unit="genesplit seed", n=len(seed_overall), spread="SE", p_adj=f"holm({len(test_keys)})")
    summary_rows = [["native ceiling BA", fmt_num(ceiling), fmt_num(c["test_ba_se"]), ""]]
    if not np.isclose(ceiling, c["test_ba_set2comp_mean"]): # Same classifiers/test sets by construction, only shown if they diverge
        summary_rows.append(["native ceiling BA, recon target", fmt_num(c["test_ba_set2comp_mean"]), fmt_num(c["test_ba_set2comp_se"]), ""])
    summary_rows += [
        ["full transform ΔBA", fmt_num(r["delta_ba_mean"], signed=True), fmt_num(r["delta_ba_se"]), f"{r['delta_ba_mean'] / ceiling * 100:+.1f}%"],
        ["reconstruction-only ΔBA", fmt_num(r["delta_ba_set2comp_mean"], signed=True), fmt_num(r["delta_ba_set2comp_se"]), f"{r['delta_ba_set2comp_mean'] / ceiling * 100:+.1f}%"],
        ["transform - reconstruction", fmt_num(r["diff"], signed=True), fmt_num(r["diff_se"]), f"{r['diff'] / ceiling * 100:+.1f}%"]]
    print_table(["", "mean", "SE", "rel. to ceiling"], summary_rows)
    tests = [("transform - reconstruction", "paired", results["rotation_vs_reconstruction"]),
             ("transform - 0", "one-sample", results["transform_vs_baseline"])]
    print_table(["contrast", "test", "diff", "SE", "t", "df", "p", "p_adj", "d"],
                [[label, test, fmt_num(t["diff"], signed=True), fmt_num(t["diff_se"]), f"{t['t']:.2f}", t["n"] - 1,
                  fmt_p(t["p"]), fmt_p(t["p_holm"]), f"{t['cohen_d']:.2f}"] for label, test, t in tests])

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        test_cols = ["n", "diff", "diff_se", "t", "p", "p_holm", "cohen_d"]
        tests_df = pd.DataFrame([{"comparison": k, **{col: results[k][col] for col in test_cols}} for k in test_keys])
        tests_df.to_csv("../results/reported_stats/fig23_rmsd_recognition_by_cancer_global_test.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/fig23_rmsd_recognition_by_cancer_global_test.tsv")
        summary_df = pd.DataFrame([
            {"quantity": "native_ceiling_ba", "mean": c["test_ba_mean"], "se": c["test_ba_se"]},
            {"quantity": "native_ceiling_ba_set2comp", "mean": c["test_ba_set2comp_mean"], "se": c["test_ba_set2comp_se"]},
            {"quantity": "transform_delta_ba", "mean": r["delta_ba_mean"], "se": r["delta_ba_se"]},
            {"quantity": "reconstruction_delta_ba", "mean": r["delta_ba_set2comp_mean"], "se": r["delta_ba_set2comp_se"]},
            {"quantity": "baseline_rmsd", "mean": results["baseline_rmsd"]["mean"], "se": results["baseline_rmsd"]["se"]}])
        summary_df.to_csv("../results/reported_stats/fig23_rmsd_recognition_by_cancer_global_summary.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/fig23_rmsd_recognition_by_cancer_global_summary.tsv")

        by_tissue = stats_long.groupby("tissue").agg( # Per-tissue mean +/- SD across seeds, as plotted in create_figure_23
            n=("delta_ba", "size"),
            delta_ba_mean=("delta_ba", "mean"), delta_ba_std=("delta_ba", "std"),
            rmsd_mean=("transform_rmsd", "mean"), rmsd_std=("transform_rmsd", "std"),
            test_ba_mean=("test_ba", "mean"), test_ba_std=("test_ba", "std"))
        by_tissue = by_tissue.sort_values("test_ba_mean", ascending=False).reset_index()
        by_tissue.to_csv("../results/reported_stats/fig23_rmsd_recognition_by_cancer_by_tissue.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/fig23_rmsd_recognition_by_cancer_by_tissue.tsv")

    return seed_overall, results

def create_figure_23(
        df: pd.DataFrame,
        outfile = None, #"../figures/svgs/fig23_rmsd_recognition_by_cancer.svg",
        color_a = "#d62728",
        color_b = "#1f77b4",
        color_c = "#2ca02c"):

    '''Creates RMSD and BA relative to baseline by cancer type plot.
        - df: stats_long from prepare_data_23'''

    opts = get_plot_options()
    FS_LABEL = plt.rcParams["axes.labelsize"]
    FS_TICK = plt.rcParams["xtick.labelsize"]
    FS_LEGEND = plt.rcParams["legend.fontsize"]
    PLOT_W, PLOT_H = opts["fullwidth"], 3.5
    MARGIN = opts["ylabel_margin"]
    FIG_WIDTH = MARGIN + PLOT_W
    FIG_HEIGHT = PLOT_H

    tissue_ba = df.groupby("tissue")["test_ba"].mean()
    tissues = tissue_ba.sort_values(ascending=False).index

    x = np.arange(len(tissues))
    xlim = (-0.5, len(tissues) - 0.5)

    with plt.rc_context({"font.family": "sans-serif", "font.size": FS_TICK}):
        fig, axes = plt.subplots(
            3, 1, figsize=(FIG_WIDTH, FIG_HEIGHT), sharex=True,
            gridspec_kw={"height_ratios": [1.2, 1.2, 0.35], "hspace": 0})
        ax1, ax2, ax3 = axes
        fig.subplots_adjust(left=MARGIN / FIG_WIDTH, right=1.0, top=1.0, bottom=0.0)

        fig.canvas.draw()
        to_inches = fig.dpi_scale_trans.inverted()
        cell_width_in = ax1.get_window_extent().transformed(to_inches).width / len(tissues)
        total_height_in = sum(ax.get_window_extent().transformed(to_inches).height for ax in axes)
        k = cell_width_in / total_height_in
        strip_ratio = 2.4 * k / (1 - k)
        gs = ax1.get_gridspec()
        gs.set_height_ratios([1.2, 1.2, strip_ratio])
        bottoms, tops, lefts, rights = gs.get_grid_positions(fig)
        for i, ax in enumerate(axes):
            ax.set_position([lefts[0], bottoms[i], rights[0] - lefts[0], tops[i] - bottoms[i]])

        dodge = 0.15
        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["transform_rmsd"]
            ax1.errorbar(x[i], y.mean(), yerr=y.std(), fmt="o", color=color_a, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        baseline_rmsd = df["recon_rmsd_target"].mean()
        ax1.axhline(y=baseline_rmsd, color=color_a, linestyle="--", linewidth=1.5, alpha=0.8, zorder=1)

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["delta_ba"]
            ax2.errorbar(x[i] - dodge, y.mean(), yerr=y.std(), fmt="D", color=color_b, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["delta_ba_set2comp"]
            ax2.errorbar(x[i] + dodge, y.mean(), yerr=y.std(), fmt="^", color=color_c, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        ax2.axhline(y=0, color="black", linestyle="--", linewidth=1.5, alpha=0.8, zorder=1)
        ax1.set_ylim(0.039, 0.079)
        ax2.set_ylim(-0.30, 0.10)

        boundaries = np.arange(len(tissues) + 1) - 0.5
        for ax in [ax1, ax2]:
            ax.set_axisbelow(True)
            ax.set_xlim(xlim)
            ax.set_xticks(boundaries, minor=True)
            ax.tick_params(axis="x", which="minor", length=0)
            ax.grid(axis="x", which="minor", color="lightgrey", alpha=0.5)

        ax1.set_ylabel("Transform Error (RMSD)", color=color_a, size=FS_TICK)
        ax1.tick_params(axis="y", labelcolor=color_a)
        ax1.yaxis.set_major_locator(MaxNLocator(prune="lower"))
        ax2.set_ylabel("Δ Subtype Recognition (BA)", color="black", size=FS_TICK)
        ax2.tick_params(axis="y", labelcolor="black")
        set_ylabel_margin(ax1, PLOT_W, side="left")
        set_ylabel_margin(ax2, PLOT_W, side="left")
        ax2.yaxis.set_major_locator(MaxNLocator(prune="upper"))

        series_handles = [
            Line2D([0], [0], color=color_b, marker="D", markersize=5, linewidth=1.5, label="Input-Space Transform (Mean ΔBA)"),
            Line2D([0], [0], color=color_c, marker="^", markersize=5, linewidth=1.5, label="Reconstruction (Mean ΔBA)"),
            Line2D([0], [0], color=color_a, marker="o", markersize=5, linewidth=1.5, label="Mean RMSD"),
            Line2D([0], [0], color="black", linestyle="--", linewidth=1.5, label="Native Baseline (Δ = 0)"),
            Line2D([0], [0], color=color_a, linestyle="--", linewidth=1.5, label="Reconstruction Error (Mean RMSD)")]

        mean_ba = tissue_ba.mean()
        cmap = colormaps["PuOr"]
        norm = Normalize(vmin=tissue_ba.min(), vmax=tissue_ba.max())
        for i, tissue in enumerate(tissues):
            ax3.add_patch(
                mpatches.Rectangle((i - 0.5, 0), 1, 1,facecolor=cmap(norm(tissue_ba[tissue])), linewidth=0.5,edgecolor="lightgrey"))

        ax3.set_xlim(xlim)
        ax3.set_ylim(0, 1)
        ax3.set_yticks([0.5])
        ax3.set_yticklabels(["Native\nBaseline"], size=FS_TICK)
        ax3.tick_params(axis="y", length=0)
        ax3.set_xticks(boundaries, minor=True)
        ax3.tick_params(axis="x", which="minor", length=0)
        ax3.grid(axis="x", which="minor", color="lightgrey", alpha=0.5)
        ax3.spines["top"].set_visible(False)
        ax2.spines["bottom"].set_visible(True)
        ax3.set_xticks(x)
        ax3.set_xticklabels(tissues, size=FS_TICK, rotation=90, ha="center")
        fig.legend(handles=series_handles, bbox_to_anchor=((lefts[0] + rights[0]) / 2, -0.25), loc="upper center",
                   ncol=3, frameon=True, edgecolor="black", facecolor="white")

        pos_top = ax1.get_position()
        pos_bot = ax3.get_position()
        cbar_width = cell_width_in / fig.get_size_inches()[0] # Same width as one per-tissue cell in the ax3 strip
        cbar_ax = fig.add_axes([pos_top.x1, pos_bot.y0, cbar_width, pos_top.y1 - pos_bot.y0])
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        max_ba = tissue_ba.max()
        min_ba = tissue_ba.min()
        cbar.ax.axhline(mean_ba, color="black", linewidth=2)
        cbar.ax.axhline(max_ba, color="black", linewidth=2)
        cbar.ax.axhline(min_ba, color="black", linewidth=2)
        trans = blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
        for val in tissue_ba.values:
            cbar.ax.plot([0, 0.2], [val, val], color="black", linewidth=1.0, alpha=0.6, transform=trans)

        pad_pts = plt.rcParams["ytick.major.pad"]
        offset_trans = offset_copy(trans, fig=fig, x=pad_pts, y=0, units="points")
        cbar.ax.text(1, mean_ba, f"{mean_ba:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.ax.text(1, max_ba, f"{max_ba:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.ax.text(1, min_ba, f"{min_ba:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.ax.tick_params(labelsize=FS_TICK)
        outfile_save(fig, outfile)

    return fig

def main():
    args = get_args()
    stats_long = prepare_data_23(dim=args.dim, resultsdir=args.resultsdir, savestats=args.savestats)
    create_figure_23(df = stats_long, outfile=args.outfile)

    if args.savestats:
        test_23_global(stats_long, savestats=True)

if __name__ == "__main__":
    main()
#!/usr/bin/env python

import os
import sys
import argparse
import numpy as np
import pandas as pd
sys.path.append(os.path.abspath(".."))
from common import json_to_df, outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy import stats
from statsmodels.stats.multitest import multipletests

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from Figure_1_pancan_performance.py, formats data, and creates figure for gene split RMSD and BA by model latent dim plot")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit.{d}.json", help="Path to the json files output from Figure_1_pancan_performance.py (Ex: ../results/gene_split/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/gene_split/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from Figure_1_pancan_performance.py (Ex: ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig21_rmsd_recognition_by_dim.svg", help="Path to save the figure (Ex: ../figures/svgs/fig21_rmsd_recognition_by_dim.svg).")
    parser.add_argument("--nodecode", action="store_true", help="Flag to indicate if the json files passed to the jsonpath argument are from the nodecode experiment. Othersie, assumes regular (with reconstruction).")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: None, uses the automatic nodecode/full-transform title).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    parser.add_argument("--run_sigtesting", action="store_true", help="Also run the paired decode-vs-nodecode significance test (needs both decode and nodecode json already present; flag).")
    return parser.parse_args()

def create_joined_df(json_path:str, tsv_path:str):
        '''Creates df containing the RMSD and the BA for each seed using the tcga_genesplit outputs from the Figure_1_pancan_performance.py'''
        df = json_to_df(json_path)
        counts = df.groupby("seed").size().to_frame("n")
        agg = df.groupby("seed")[["transfer_test_balanced", "test_balanced"]].mean()
        sub_df = agg[["transfer_test_balanced", "test_balanced"]]
        rmsd_df = pd.read_csv(tsv_path, delimiter="\t")
        rmsd_df["seed"] = rmsd_df["seed"].str.replace(r'^gene_split_', '', regex=True)
        rmsd_cols = [col for col in rmsd_df.columns if col.startswith('rmsd_')]
        rmsd_series = rmsd_df.groupby('seed')[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean())) # RMSD agg = RMSD Global. tsv has sample rows with rmsd cols already being per samp
        joined = sub_df.join(rmsd_series, on="seed")
        joined = joined.join(counts)
        return joined

def prepare_data_21(dims = [64, 128, 256, 512, 768, 1024, 1280],
                 jsonpath = "../results/gene_split/tcga_genesplit.{d}.json",
                 tsvpath = "../results/gene_split/tcga_genesplit_rmsd.{d}.tsv",
                 savestats = False,
                 nodecode:bool = False):
    '''Handles Figure_1_pancan_performance.py data and returns combined and means DataFrames of per-seed RMSD and BA by dim'''
    dfs = {}
    for d in dims:
        json = jsonpath.format(d=d)
        tsv = tsvpath.format(d=d)
        dfs[d] = create_joined_df(json, tsv)

    combined = pd.concat(dfs, names=["dim", "seed"]).reset_index(level="dim")
    if (combined.groupby("seed")["n"].nunique() > 1).any():
        raise ValueError("Error: Sample size 'n' is not consistant across seeds. This is unexpected. Please review your data, and, if necessary, edit this code.")

    means = combined.groupby("dim")[["transfer_test_balanced", "test_balanced", "rmsd_2emb_1embrot", "rmsd_2raw_1embrotdec", "rmsd_2raw_2embdec"]].mean()
    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        if nodecode:
            means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_nodecode_stats.tsv", sep="\t")
        else:
            means.to_csv("../benchmarking_stats/fig21_rmsd_recognition_by_dim_stats.tsv", sep="\t")

    return combined, means

def create_figure_21(combined,
                     means,
                     outfile = None, #"../figures/svgs/fig21_rmsd_recognition_by_dim.svg",
                     nodecode:bool = False,
                     title:str = None,
                     color_a = "#d62728",
                     color_b = "#1f77b4",
                     savestats = False):
    '''Creates dual-axis RMSD and BA vs model latent dim.'''

    dims = combined["dim"].unique()
    seeds = combined.index.unique()

    opts = get_plot_options()
    PLOT_W, PLOT_H = opts["halfwidth"], 2.0
    MARGIN = opts["ylabel_margin"]
    BASE_W, BASE_H = MARGIN + PLOT_W + MARGIN, PLOT_H
    AXES_B = (MARGIN / BASE_W, 0.0, PLOT_W / BASE_W, 1.0)

    fig, ax1 = plt.subplots(figsize=(BASE_W, BASE_H))
    ax2 = ax1.twinx()
    ax1.grid(axis="y", color="lightgrey", alpha=0.5, zorder=1)
    trans_ba = blended_transform_factory(ax1.transData, ax2.transData)
    trans_ba_line = blended_transform_factory(ax1.transAxes, ax2.transData)

    if nodecode:
        rmsd_option = "rmsd_2emb_1embrot"
    else:
        rmsd_option = "rmsd_2raw_1embrotdec"
    stds = combined.groupby("dim")[[rmsd_option, "transfer_test_balanced"]].std()  # Across the 5 genesplit seeds (independent VAE retrains)

    print(f"\n### {'NODECODE' if nodecode else 'FULL'} TRANSFORM: RMSD & BA BY LATENT DIM ###")
    print("(mean ± SD across genesplit seeds)")
    cols = [("Dim", 8), ("RMSD", 18), ("BA", 18)]
    header = "".join(f"{name:<{width}}" for name, width in cols)
    print(header)
    print("-" * len(header))
    for d in dims:
        row = [
            str(d),
            f"{means.loc[d, rmsd_option]:.4f} ± {stds.loc[d, rmsd_option]:.4f}",
            f"{means.loc[d, 'transfer_test_balanced']:.4f} ± {stds.loc[d, 'transfer_test_balanced']:.4f}"]
        print("".join(f"{val:<{width}}" for val, (_, width) in zip(row, cols)))
    print()

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        suffix = "nodecode" if nodecode else "full"
        table = pd.DataFrame({
            "dim": dims,
            "rmsd_mean": [means.loc[d, rmsd_option] for d in dims],
            "rmsd_std": [stds.loc[d, rmsd_option] for d in dims],
            "ba_mean": [means.loc[d, "transfer_test_balanced"] for d in dims],
            "ba_std": [stds.loc[d, "transfer_test_balanced"] for d in dims]})
        table.to_csv(f"../results/reported_stats/fig21_rmsd_ba_by_dim_{suffix}.tsv", sep="\t", index=False)

    """ ### Code to plot each seeded run in the background ###
    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("dim")
        x = seed_data.index.tolist()

        ax1.plot(x, seed_data[rmsd_option], color=color_a, alpha=0.1, linewidth=0.5, zorder=3)
        ax1.scatter(x, seed_data[rmsd_option], color=color_a, alpha=0.15, marker = "o", s=10, zorder=3)
        ax1.plot(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.1, linewidth=0.5, transform=trans_ba, zorder=3)
        ax1.scatter(x, seed_data["transfer_test_balanced"], color=color_b, alpha=0.15, marker = "D", s=10, transform=trans_ba, zorder=3)
        """

    ax1.plot(dims, means.loc[dims, rmsd_option], color=color_a, linewidth=1.5, zorder=4)
    ax1.plot(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, linewidth=1.5, transform=trans_ba, zorder=4)
    ax1.scatter(dims, means.loc[dims, rmsd_option], color=color_a, s=16, marker="o", zorder=4, label="Mean RMSD")
    ax1.scatter(dims, means.loc[dims, "transfer_test_balanced"], color=color_b, s=16, marker="D", transform=trans_ba, zorder=4, label="Mean BA")
    ax1.errorbar(dims, means.loc[dims, rmsd_option], yerr=stds.loc[dims, rmsd_option], fmt="none", ecolor=color_a, elinewidth=1.5, capsize=3, zorder=4)
    ax1.errorbar(dims, means.loc[dims, "transfer_test_balanced"], yerr=stds.loc[dims, "transfer_test_balanced"], fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=4)
    if nodecode: # Ceiling classifier is trained directly on that dim's embedding here, so it varies by dim -- plot it as a per-dim curve rather than a flat line
        ceiling_by_dim = combined.groupby("dim")["test_balanced"].agg(["mean", "std"])
        ax1.plot(dims, ceiling_by_dim.loc[dims, "mean"], color=color_b, linewidth=1.5, linestyle="--", alpha=0.8,
                 marker="D", markersize=4, markerfacecolor="white", markeredgecolor=color_b, transform=trans_ba, zorder=2, label="Embedded/Native Baseline (Mean BA)")
        ax1.scatter(dims, ceiling_by_dim.loc[dims, "mean"], facecolors="white", edgecolors=color_b, s=16, marker="D", transform=trans_ba, zorder=2.5)
        ax1.errorbar(dims, ceiling_by_dim.loc[dims, "mean"], yerr=ceiling_by_dim.loc[dims, "std"], fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=2)
    else: # Decode ceiling is a raw-expression classifier, independent of latent dim, so one pooled value across dims is valid
        ax1.plot([0, 1], [combined["test_balanced"].mean()] * 2, color=color_b, linewidth=1.5, linestyle="--", alpha=0.8, label='Embedded/Native Baseline (Mean BA)', transform=trans_ba_line, zorder=2)
    ax1.set_ylim(0.04, 0.2)
    ax2.set_ylim(0.4, 0.8)
    ax1.set_xlabel("Model Latent Dimensions")

    if nodecode:
        ax1.set_ylabel("Alignment Error (RMSD)", color=color_a)
        ax1.set_title(title if title is not None else "No Decode Transform")
        if outfile is not None:
            if not outfile.endswith(".svg"):
                outfile += ".svg"
            outfile = outfile.replace(".svg", "_nodecode.svg")

    else:
        ax1.set_ylabel("Transform Error (RMSD)", color=color_a)
        ax1.set_title(title if title is not None else "Full Transform")
        floor_by_dim = combined.groupby("dim")["rmsd_2raw_2embdec"].agg(["mean", "std"])
        ax1.plot(dims, floor_by_dim.loc[dims, "mean"], color=color_a, linewidth=1.5, linestyle="--", alpha=0.8,
                 marker="o", markersize=4, markerfacecolor="white", markeredgecolor=color_a, zorder=2, label="Reconstruction Error (Mean RMSD)")
        ax1.scatter(dims, floor_by_dim.loc[dims, "mean"], facecolors="white", edgecolors=color_a, s=16, marker="o", zorder=2.5)
        ax1.errorbar(dims, floor_by_dim.loc[dims, "mean"], yerr=floor_by_dim.loc[dims, "std"], fmt="none", ecolor=color_a, elinewidth=1.5, capsize=3, zorder=2)

    ax2.set_ylabel("Subtype Recognition (BA)", color=color_b)
    ax1.tick_params(axis="y", labelcolor=color_a)
    ax2.tick_params(axis="y", labelcolor=color_b)
    ax1.set_xticks(dims)
    ax1.set_xticklabels(dims)
    ax1.set_position(AXES_B)
    ax2.set_position(AXES_B)

    set_ylabel_margin(ax1, PLOT_W, side="left")
    set_ylabel_margin(ax2, PLOT_W, side="right")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, -0.70), bbox_transform=ax1.transAxes, ncol=4, frameon=True, edgecolor="black", facecolor="white")
    pad_canvas_for_legend(fig, BASE_W, BASE_H)
    outfile_save(fig, outfile, bbox_inches=None)

    return fig

def report_fnd_stats(dims = [64, 128, 256, 512, 768, 1024, 1280],
                               jsonpath_decode = "../results/gene_split/tcga_genesplit.{d}.json",
                               jsonpath_nodecode = "../results/gene_split/tcga_genesplit_nodecode.{d}.json",
                               savestats = False):
    '''Paired (by dim, seed) comparison of transfer BA between the full and nodecode gene-split dim sweeps. Needs both variants, so it can't be derived from a single prepare_data_21/create_figure_21 call.'''

    def dim_seed_ba(jsonpath_template):
        frames = [json_to_df(jsonpath_template.format(d=d)).assign(dim=d) for d in dims]
        df = pd.concat(frames, ignore_index=True)
        return df.groupby(["dim", "seed"])[["test_balanced", "transfer_test_balanced"]].mean().reset_index()
    
    decode_df = dim_seed_ba(jsonpath_decode)
    nodecode_df = dim_seed_ba(jsonpath_nodecode)
    merged = decode_df.merge(nodecode_df, on=["dim", "seed"], suffixes=("_decode", "_nodecode"))
    merged["ratio_decode"] = merged["transfer_test_balanced_decode"] / merged["test_balanced_decode"]
    merged["ratio_nodecode"] = merged["transfer_test_balanced_nodecode"] / merged["test_balanced_nodecode"]
    merged["diff_ba"] = merged["transfer_test_balanced_nodecode"] - merged["transfer_test_balanced_decode"]
    merged["diff_ratio"] = merged["ratio_nodecode"] - merged["ratio_decode"]

    n = len(merged)
    t_ba, p_ba = stats.ttest_rel(merged["transfer_test_balanced_nodecode"], merged["transfer_test_balanced_decode"])
    t_ratio, p_ratio = stats.ttest_rel(merged["ratio_nodecode"], merged["ratio_decode"])
    wins = int((merged["diff_ba"] > 0).sum())

    # Decode ceiling is a raw-expression classifier independent of dim, so collapse to one value per seed first.
    ceiling_decode_by_seed = merged.groupby("seed")["test_balanced_decode"].mean()
    ceiling_decode_mean, ceiling_decode_std = ceiling_decode_by_seed.mean(), ceiling_decode_by_seed.std(ddof=1)
    ceiling_nodecode_by_dim = merged.groupby("dim")["test_balanced_nodecode"].agg(["mean", "std"])

    print("\n### FULL TRANSFORM VS NO-DECODE TRANSFER BA (PAIRED BY DIM x SEED) ###")
    print(f"Paired by (dim, seed): {len(dims)} dims x {merged['seed'].nunique()} seeds = {n} combos")
    print(f"Nodecode favored in {wins}/{n} dim x seed combos")
    print(f"Decode native ceiling (dim-independent): {ceiling_decode_mean:.4f} ± {ceiling_decode_std:.4f} (SD, n=5 seeds)")
    for d, r in ceiling_nodecode_by_dim.iterrows():
        print(f"Nodecode native ceiling, dim={d}: {r['mean']:.4f} ± {r['std']:.4f} (SD, n=5 seeds)")
    print(f"Ceiling-normalized ratio (transfer_test_balanced / test_balanced), nodecode - decode: {merged['diff_ratio'].mean():.4f} ± {merged['diff_ratio'].std(ddof=1) / np.sqrt(n):.4f} (SE), paired t({n-1})={t_ratio:.2f}, p={p_ratio:.3g}")

    dim_results = {}
    for d, g in merged.groupby("dim"):
        t_stat, p_val = stats.ttest_rel(g["transfer_test_balanced_nodecode"], g["transfer_test_balanced_decode"])
        dim_results[d] = {
            "mean_diff_ba": g["diff_ba"].mean(),
            "se_diff_ba": g["diff_ba"].std(ddof=1) / np.sqrt(len(g)),
            "t": t_stat,
            "p": p_val,
            "n_seeds": len(g),
            "ceiling_nodecode_mean": ceiling_nodecode_by_dim.loc[d, "mean"],
            "ceiling_nodecode_std": ceiling_nodecode_by_dim.loc[d, "std"]}

    _, p_holm, _, _ = multipletests([v["p"] for v in dim_results.values()], method="holm")
    for d, p_adj in zip(dim_results.keys(), p_holm):
        dim_results[d]["p_holm"] = p_adj

    print()
    for d, r in dim_results.items():
        print(f"dim={d} (n={r['n_seeds']} seeds): ΔBA (nodecode - decode) = {r['mean_diff_ba']:+.4f} ± {r['se_diff_ba']:.4f} (SE), paired t={r['t']:.2f}, p={r['p']:.3g}, p_holm={r['p_holm']:.3g}")
    print(f"\nPooled average ΔBA across all dims (n={n} dim x seed combos): {merged['diff_ba'].mean():+.4f} ± {merged['diff_ba'].std(ddof=1) / np.sqrt(n):.4f} (SE), paired t({n-1})={t_ba:.2f}, p={p_ba:.3g}")

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        dim_table = pd.DataFrame(dim_results).T
        dim_table.index.name = "dim"
        dim_table.to_csv("../results/reported_stats/fig21_decode_vs_nodecode_by_dim.tsv", sep="\t")
        pooled = pd.DataFrame([{
            "n": n,
            "diff_ba_mean": merged["diff_ba"].mean(), "diff_ba_se": merged["diff_ba"].std(ddof=1) / np.sqrt(n), "t_ba": t_ba, "p_ba": p_ba,
            "diff_ratio_mean": merged["diff_ratio"].mean(), "diff_ratio_se": merged["diff_ratio"].std(ddof=1) / np.sqrt(n), "t_ratio": t_ratio, "p_ratio": p_ratio,
            "wins": wins,
            "ceiling_decode_mean": ceiling_decode_mean, "ceiling_decode_std": ceiling_decode_std}])
        pooled.to_csv("../results/reported_stats/fig21_decode_vs_nodecode_pooled.tsv", sep="\t", index=False)

def main():
    args = get_args()
    combined, means = prepare_data_21(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, savestats=args.savestats, nodecode=args.nodecode)
    create_figure_21(combined, means, outfile = args.outfile, nodecode=args.nodecode, title=args.title, savestats=args.savestats)
    if args.run_sigtesting:
        report_fnd_stats(dims=args.dims, savestats=args.savestats)

if __name__ == "__main__":
    main()
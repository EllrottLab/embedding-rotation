#!/usr/bin/env python

import os
import sys
import argparse
import numpy as np
import pandas as pd
sys.path.append(os.path.abspath(".."))
from common import json_to_df, outfile_save, pad_canvas_for_legend, get_plot_options, set_ylabel_margin, fmt_num, fmt_p, print_header, print_table
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy import stats
from statsmodels.stats.multitest import multipletests

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from gene_split_transform.py, formats data, and creates figure for gene split RMSD and BA by model latent dim plot")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-j", "--jsonpath", type=str, default="../results/gene_split/tcga_genesplit.{d}.json", help="Path to the json files output from gene_split_transform.py (Ex: ../results/gene_split/tcga_genesplit.{d}.json).")
    parser.add_argument("-t", "--tsvpath", type=str, default="../results/gene_split/tcga_genesplit_rmsd.{d}.tsv", help="Path to the tsv files output from gene_split_transform.py (Ex: ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig21_rmsd_recognition_by_dim.svg", help="Path to save the figure (Ex: ../figures/svgs/fig21_rmsd_recognition_by_dim.svg).")
    parser.add_argument("--embedding", action="store_true", help="Flag to indicate the json files passed to the jsonpath argument are from the embedding-space transform (no decoding). Otherwise, assumes the input-space transform (decoded).")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: None, uses the automatic embedding-space/input-space title).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    parser.add_argument("--run_sigtesting", action="store_true", help="Also run the paired input-space vs embedding-space significance test (needs both input-space and embedding-space json already present; flag).")
    return parser.parse_args()

def create_joined_df(json_path:str, tsv_path:str):
        '''Creates df containing the RMSD and the BA for each seed using the tcga_genesplit outputs from the gene_split_transform.py'''
        df = json_to_df(json_path)
        counts = df.groupby("seed").size().to_frame("n")
        agg = df.groupby("seed")[["transfer_test_ba", "test_ba"]].mean()
        sub_df = agg[["transfer_test_ba", "test_ba"]]
        rmsd_df = pd.read_csv(tsv_path, delimiter="\t", dtype={"seed": str})
        rmsd_cols = [col for col in rmsd_df.columns if "rmsd" in col]
        rmsd_series = rmsd_df.groupby('seed')[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean())) # RMSD agg = RMSD Global. tsv has sample rows with rmsd cols already being per samp
        joined = sub_df.join(rmsd_series, on="seed")
        joined = joined.join(counts)
        return joined

def prepare_data_21(dims = [64, 128, 256, 512, 768, 1024, 1280],
                 jsonpath = "../results/gene_split/tcga_genesplit.{d}.json",
                 tsvpath = "../results/gene_split/tcga_genesplit_rmsd.{d}.tsv",
                 savestats = False,
                 nodecode:bool = False):
    '''Handles gene_split_transform.py data and returns combined and means DataFrames of per-seed RMSD and BA by dim'''
    dfs = {}
    for d in dims:
        json = jsonpath.format(d=d)
        tsv = tsvpath.format(d=d)
        dfs[d] = create_joined_df(json, tsv)

    combined = pd.concat(dfs, names=["dim", "seed"]).reset_index(level="dim")
    if (combined.groupby("seed")["n"].nunique() > 1).any():
        raise ValueError("Error: Sample size 'n' is not consistant across seeds. This is unexpected. Please review your data, and, if necessary, edit this code.")

    means = combined.groupby("dim")[["transfer_test_ba", "test_ba", "alignment_rmsd", "transform_rmsd", "recon_rmsd_target"]].mean()
    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        if nodecode:
            stats_path = "../benchmarking_stats/fig21_rmsd_recognition_by_dim_embedding_stats.tsv"
        else:
            stats_path = "../benchmarking_stats/fig21_rmsd_recognition_by_dim_stats.tsv"
        means.to_csv(stats_path, sep="\t")
        print(f"Saved {stats_path}")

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
        rmsd_option = "alignment_rmsd"
    else:
        rmsd_option = "transform_rmsd"
    stds = combined.groupby("dim")[[rmsd_option, "transfer_test_ba"]].std()  # Across the 5 genesplit seeds (independent VAE retrains)
    floor_by_dim = combined.groupby("dim")["recon_rmsd_target"].agg(["mean", "std"]) # Reconstruction-floor line (full transform only)

    print_header(f"fig21  RMSD and BA by latent dim, {'embedding-space' if nodecode else 'input-space'} transform", unit="genesplit seed", n=len(seeds), spread="SD")
    print_table(["dim", "RMSD", "SD", "BA", "SD"],
                [[d, fmt_num(means.loc[d, rmsd_option]), fmt_num(stds.loc[d, rmsd_option]),
                  fmt_num(means.loc[d, "transfer_test_ba"]), fmt_num(stds.loc[d, "transfer_test_ba"])] for d in dims])

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        suffix = "embedding" if nodecode else "input"
        table = pd.DataFrame({
            "dim": dims,
            "rmsd_mean": [means.loc[d, rmsd_option] for d in dims],
            "rmsd_std": [stds.loc[d, rmsd_option] for d in dims],
            "ba_mean": [means.loc[d, "transfer_test_ba"] for d in dims],
            "ba_std": [stds.loc[d, "transfer_test_ba"] for d in dims]})
        if not nodecode:
            table["floor_rmsd_mean"] = [floor_by_dim.loc[d, "mean"] for d in dims]
            table["floor_rmsd_std"] = [floor_by_dim.loc[d, "std"] for d in dims]
        table_path = f"../results/reported_stats/fig21_rmsd_ba_by_dim_{suffix}.tsv"
        table.to_csv(table_path, sep="\t", index=False)
        print(f"Saved {table_path}")

    """ ### Code to plot each seeded run in the background ###
    for seed in seeds:
        seed_data = combined[combined.index == seed].set_index("dim")
        x = seed_data.index.tolist()

        ax1.plot(x, seed_data[rmsd_option], color=color_a, alpha=0.1, linewidth=0.5, zorder=3)
        ax1.scatter(x, seed_data[rmsd_option], color=color_a, alpha=0.15, marker = "o", s=10, zorder=3)
        ax1.plot(x, seed_data["transfer_test_ba"], color=color_b, alpha=0.1, linewidth=0.5, transform=trans_ba, zorder=3)
        ax1.scatter(x, seed_data["transfer_test_ba"], color=color_b, alpha=0.15, marker = "D", s=10, transform=trans_ba, zorder=3)
        """

    ax1.plot(dims, means.loc[dims, rmsd_option], color=color_a, linewidth=1.5, zorder=4)
    ax1.plot(dims, means.loc[dims, "transfer_test_ba"], color=color_b, linewidth=1.5, transform=trans_ba, zorder=4)
    ax1.scatter(dims, means.loc[dims, rmsd_option], color=color_a, s=16, marker="o", zorder=4, label="Mean RMSD")
    ax1.scatter(dims, means.loc[dims, "transfer_test_ba"], color=color_b, s=16, marker="D", transform=trans_ba, zorder=4, label="Mean BA")
    ax1.errorbar(dims, means.loc[dims, rmsd_option], yerr=stds.loc[dims, rmsd_option], fmt="none", ecolor=color_a, elinewidth=1.5, capsize=3, zorder=4)
    ax1.errorbar(dims, means.loc[dims, "transfer_test_ba"], yerr=stds.loc[dims, "transfer_test_ba"], fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=4)
    if nodecode: #curve rather than line
        ceiling_by_dim = combined.groupby("dim")["test_ba"].agg(["mean", "std"])
        ax1.plot(dims, ceiling_by_dim.loc[dims, "mean"], color=color_b, linewidth=1.5, linestyle="--", alpha=0.8,
                 marker="D", markersize=4, markerfacecolor="white", markeredgecolor=color_b, transform=trans_ba, zorder=2, label="Embedded/Native Baseline (Mean BA)")
        ax1.scatter(dims, ceiling_by_dim.loc[dims, "mean"], facecolors="white", edgecolors=color_b, s=16, marker="D", transform=trans_ba, zorder=2.5)
        ax1.errorbar(dims, ceiling_by_dim.loc[dims, "mean"], yerr=ceiling_by_dim.loc[dims, "std"], fmt="none", ecolor=color_b, elinewidth=1.5, capsize=3, transform=trans_ba, zorder=2)
    else: # one pooled value
        ax1.plot([0, 1], [combined["test_ba"].mean()] * 2, color=color_b, linewidth=1.5, linestyle="--", alpha=0.8, label='Embedded/Native Baseline (Mean BA)', transform=trans_ba_line, zorder=2)
    ax1.set_ylim(0.04, 0.2)
    ax2.set_ylim(0.4, 0.8)
    ax1.set_xlabel("Model Latent Dimensions")

    if nodecode:
        ax1.set_ylabel("Alignment Error (RMSD)", color=color_a)
        ax1.set_title(title if title is not None else "Embedding-Space Transform")
        if outfile is not None:
            if not outfile.endswith(".svg"):
                outfile += ".svg"
            outfile = outfile.replace(".svg", "_embedding.svg")

    else:
        ax1.set_ylabel("Transform Error (RMSD)", color=color_a)
        ax1.set_title(title if title is not None else "Input-Space Transform")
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
        return df.groupby(["dim", "seed"])[["test_ba", "transfer_test_ba"]].mean().reset_index()
    
    decode_df = dim_seed_ba(jsonpath_decode)
    nodecode_df = dim_seed_ba(jsonpath_nodecode)
    merged = decode_df.merge(nodecode_df, on=["dim", "seed"], suffixes=("_decode", "_nodecode"))
    merged["ratio_decode"] = merged["transfer_test_ba_decode"] / merged["test_ba_decode"]
    merged["ratio_nodecode"] = merged["transfer_test_ba_nodecode"] / merged["test_ba_nodecode"]
    merged["delta_ba"] = merged["transfer_test_ba_nodecode"] - merged["transfer_test_ba_decode"]
    merged["diff_ratio"] = merged["ratio_nodecode"] - merged["ratio_decode"]

    n = len(merged)
    wins = int((merged["delta_ba"] > 0).sum())

    seed_means = merged.groupby("seed")[["transfer_test_ba_nodecode", "transfer_test_ba_decode", "ratio_nodecode", "ratio_decode", "delta_ba", "diff_ratio"]].mean()
    n_seeds = len(seed_means)
    t_ba, p_ba = stats.ttest_rel(seed_means["transfer_test_ba_nodecode"], seed_means["transfer_test_ba_decode"])
    t_ratio, p_ratio = stats.ttest_rel(seed_means["ratio_nodecode"], seed_means["ratio_decode"])

    ceiling_decode_by_seed = merged.groupby("seed")["test_ba_decode"].mean()
    ceiling_decode_mean, ceiling_decode_std = ceiling_decode_by_seed.mean(), ceiling_decode_by_seed.std(ddof=1)
    ceiling_nodecode_by_dim = merged.groupby("dim")["test_ba_nodecode"].agg(["mean", "std"])

    dim_results = {}
    for d, g in merged.groupby("dim"):
        t_stat, p_val = stats.ttest_rel(g["transfer_test_ba_nodecode"], g["transfer_test_ba_decode"])
        dim_results[d] = {
            "diff": g["delta_ba"].mean(),
            "diff_se": g["delta_ba"].std(ddof=1) / np.sqrt(len(g)),
            "t": t_stat,
            "p": p_val,
            "n": len(g),
            "ceiling_embedding_mean": ceiling_nodecode_by_dim.loc[d, "mean"],
            "ceiling_embedding_std": ceiling_nodecode_by_dim.loc[d, "std"]}

    _, p_holm, _, _ = multipletests([v["p"] for v in dim_results.values()], method="holm")
    for d, p_adj in zip(dim_results.keys(), p_holm):
        dim_results[d]["p_holm"] = p_adj

    print_header("fig21  transfer BA, embedding-space vs input-space transform", unit="genesplit seed", n=n_seeds,
                 contrast="embedding - input (paired)", p_adj=f"holm({len(dim_results)})")
    ceiling_rows = [["input, all dims", fmt_num(ceiling_decode_mean), fmt_num(ceiling_decode_std)]]
    ceiling_rows += [[f"embedding, dim {d}", fmt_num(r["mean"]), fmt_num(r["std"])] for d, r in ceiling_nodecode_by_dim.iterrows()]
    print_table(["native ceiling BA", "mean", "SD"], ceiling_rows)
    print_table(["dim", "ΔBA", "SE", "t", "df", "p", "p_adj"],
                [[d, fmt_num(r["diff"], signed=True), fmt_num(r["diff_se"]), f"{r['t']:.2f}", r["n"] - 1, fmt_p(r["p"]), fmt_p(r["p_holm"])]
                 for d, r in dim_results.items()])
    print(f"pooled: per-seed mean over {len(dims)} dims; embedding higher in {wins}/{n} dim x seed pairs")
    print_table(["pooled", "diff", "SE", "t", "df", "p"], [
        ["ΔBA", fmt_num(seed_means["delta_ba"].mean(), signed=True), fmt_num(seed_means["delta_ba"].sem()), f"{t_ba:.2f}", n_seeds - 1, fmt_p(p_ba)],
        ["Δ(BA/ceiling)", fmt_num(seed_means["diff_ratio"].mean(), signed=True), fmt_num(seed_means["diff_ratio"].sem()), f"{t_ratio:.2f}", n_seeds - 1, fmt_p(p_ratio)]])

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        dim_table = pd.DataFrame([{"dim": d, **r} for d, r in dim_results.items()])
        dim_table = dim_table[["dim", "n", "diff", "diff_se", "t", "p", "p_holm", "ceiling_embedding_mean", "ceiling_embedding_std"]]
        dim_table.to_csv("../results/reported_stats/fig21_input_vs_embedding_by_dim.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/fig21_input_vs_embedding_by_dim.tsv")
        pooled = pd.DataFrame([{
            "n": n_seeds, "n_pairs": n, "wins": wins,
            "delta_ba": seed_means["delta_ba"].mean(), "delta_ba_se": seed_means["delta_ba"].sem(), "ba_t": t_ba, "ba_p": p_ba,
            "ratio_diff": seed_means["diff_ratio"].mean(), "ratio_diff_se": seed_means["diff_ratio"].sem(), "ratio_t": t_ratio, "ratio_p": p_ratio,
            "ceiling_input_mean": ceiling_decode_mean, "ceiling_input_std": ceiling_decode_std}])
        pooled.to_csv("../results/reported_stats/fig21_input_vs_embedding_pooled.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/fig21_input_vs_embedding_pooled.tsv")

def main():
    args = get_args()
    combined, means = prepare_data_21(dims=args.dims, jsonpath=args.jsonpath, tsvpath=args.tsvpath, savestats=args.savestats, nodecode=args.embedding)
    create_figure_21(combined, means, outfile = args.outfile, nodecode=args.embedding, title=args.title, savestats=args.savestats)
    if args.run_sigtesting:
        report_fnd_stats(dims=args.dims, savestats=args.savestats)

if __name__ == "__main__":
    main()
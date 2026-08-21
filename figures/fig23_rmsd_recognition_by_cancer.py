#!/usr/bin/env python3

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
from common import load_tcga_types, json_to_df, outfile_save, get_plot_options, set_ylabel_margin
import matplotlib.pyplot as plt
import urllib.request

def get_args():
    parser = argparse.ArgumentParser(description="Takes output from Figure_1_pancan_performance.py, formats data, and creates transform RMSD and BA relative to baseline by cancer type plot.")
    parser.add_argument("-d", "--dim", nargs="+", type=int, default=1024, help="Latent dimension to evaluate, matching benchmarking_figures.ipynb's best_dim (Ex: 1024).")
    parser.add_argument("-r", "--resultsdir", type=str, default="../results/gene_split/", help="Directory containing json and tsv result files (Ex: ../results).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/svgs/fig23_rmsd_recognition_by_cancer.svg", help="Path to save the figure (default: None -> No Save).")
    parser.add_argument("-s", "--s4path", type=str, default="../data/S4.csv", help="Path to Table S4 CSV (Ex: ../data/S4.csv).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    return parser.parse_args()

def get_cancer_datatypes(s4path: str = "../data/S4.csv"): # This is unused now. Consider removing if never used within a figure. 
    '''Returns a DataFrame joining Top Model Input Data Type and Original Data Type per TCGA cancer cohort from Classification of non-TCGA cancer samples to TCGA molecular subtypes using compact feature sets.'''
    if not os.path.exists(s4path): # wget -O ../data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx
        print("S4 File not Found. Attempting download...")
        xlsx_path = s4path.replace(".csv", ".xlsx")
        urllib.request.urlretrieve(
            "https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx",
            xlsx_path)
        pd.read_excel(xlsx_path, header=1).to_csv(s4path, index=False)
        if not os.path.exists(s4path):
            raise FileNotFoundError(f"Download Failed! {s4path} not found. \n\tTry downloading, then converting to csv manually: wget -O ../data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx ")
        print(f"Download Successful. Continuing... {s4path}")

    original_diagnosis = {
    "ESCC":     "iCluster",
    "KIRCKICH": "Histology",
    "UVM":      "COCA",
    "PAAD":     "Other",
    "TGCT":     "Histology",
    "PRAD":     "Multiple",
    "MESO":     "iCluster",
    "CESC":     "iCluster",
    "SKCM":     "Mutation",
    "SARC":     "Histology",
    "THYM":     "COCA",
    "ACC":      "COCA",
    "PCPG":     "mRNA",
    "UCEC":     "Multiple",
    "KIRP":     "COCA",
    "LGGGBM":   "Multiple",
    "BRCA":     "mRNA",
    "OV":       "mRNA",
    "LIHCCHOL": "Other",
    "HNSC":     "Multiple",
    "LUAD":     "mRNA",
    "BLCA":     "mRNA",
    "THCA":     "Mutation",
    "LUSC":     "mRNA",
    "GEA":      "Multiple",
    "COADREAD": "Multiple"
    }  # Manually pulled from -> https://www.sciencedirect.com/science/article/pii/S153561082400477X?via%3Dihub#fig4 # We should delete this later
    
    tcga = pd.DataFrame(load_tcga_types())["type"].values
    tcga = list(set([entry.split("_")[0] for entry in tcga]))
    S4 = pd.read_csv(s4path, header=1)
    S4 = S4[S4["Cancer Cohort"].isin(tcga)][["Cancer Cohort", "Top Model Input Data Type"]]

    original_df = (pd.DataFrame(original_diagnosis.items(), columns=["Cancer Cohort", "Original Data Type"]).set_index("Cancer Cohort"))
    joined = S4.join(original_df, on="Cancer Cohort")

    missing = joined[joined["Original Data Type"].isna()]["Cancer Cohort"].tolist()
    if missing:
        raise ValueError(f"Missing original_diagnosis entries for: {missing}... Download with $ wget -O ../data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx and re-run.")

    return joined

def prepare_data_23(
        dim:int = 1024,
        resultsdir:str = "../results/gene_split",
        jsonbase:str = "tcga_genesplit",
        tsvbase:str = "tcga_genesplit_rmsd",
        savestats:bool = False,
        rmsd_sort_col:str = "rmsd_2raw_1embrotdec",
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
        all_dfs_concat.rename(columns={"cancer": "tissue"}, inplace=True)

        test_cols = [c for c in all_dfs_concat.columns if "test_per_class_" in c and "transfer" not in c and c.endswith("_f1")]
        transfer_cols = [c for c in all_dfs_concat.columns if "transfer_test_per_class_" in c and c.endswith("_f1")]

        test_long = all_dfs_concat.melt(
            id_vars=["seed", "fold", "dim", "tissue"],
            value_vars=test_cols,
            var_name="subtype",
            value_name="test")

        transfer_long = all_dfs_concat.melt(
            id_vars=["seed", "fold", "dim", "tissue"],
            value_vars=transfer_cols,
            var_name="subtype",
            value_name="trans")

        test_long["subtype"] = test_long["subtype"].str.replace("test_per_class_", "").str.replace("_f1", "")
        test_long = test_long[["seed", "fold", "dim", "tissue", "subtype", "test"]]
        transfer_long["subtype"] = transfer_long["subtype"].str.replace("transfer_test_per_class_", "").str.replace("_f1", "")
        transfer_long = transfer_long[["seed", "fold", "dim", "tissue", "subtype", "trans"]]

        merged = test_long.merge(transfer_long, on=["seed", "fold", "dim", "tissue", "subtype"], how="inner")
        merged["delta"] = merged["trans"] - merged["test"]

        if aggregate_seed:
            return merged.groupby(["tissue", "seed", "dim"])[["test", "trans", "delta"]].mean().reset_index()
        return merged[["tissue", "seed", "dim", "fold", "subtype", "test", "trans", "delta"]]

    join_keys = ["tissue", "seed", "dim"] if aggregate_seed else ["tissue", "seed", "dim", "fold", "subtype"]
    latentstats_long = compute_delta(all_dfs).rename(columns={"test": "test_standard", "trans": "trans_standard", "delta": "delta_standard"})

    raw_concat = pd.concat(all_dfs)
    raw_concat.rename(columns={"cancer": "tissue"}, inplace=True)
    ba_cols = [c for c in ["test_balanced", "transfer_test_balanced"] if c in raw_concat.columns]

    if ba_cols:
        ba_keys = ["tissue", "seed", "dim"] if aggregate_seed else ["tissue", "seed", "dim", "fold"]
        ba_summary = raw_concat.groupby(ba_keys)[ba_cols].mean().reset_index() if aggregate_seed else raw_concat[ba_keys + ba_cols]
        latentstats_long = latentstats_long.merge(ba_summary, on=ba_keys, how="left")

    if load_set2comp:
        latentstats_set2comp = compute_delta(all_dfs_set2comp)[join_keys + ["delta"]].rename(columns={"delta": "delta_set2comp"})
        latentstats_long = latentstats_long.merge(latentstats_set2comp, on=join_keys, how="left")

    rmsd_df = pd.concat(all_rmsd_dfs)
    rmsd_df.set_index("sample", inplace=True)

    tcga_types = load_tcga_types()
    pancan_samples = tcga_types.index.intersection(rmsd_df.index)
    rmsd_pancan = rmsd_df.loc[rmsd_df.index.isin(pancan_samples)]
    rmsd_pancan_with_tissue = rmsd_pancan.copy()
    rmsd_pancan_with_tissue["tissue"] = rmsd_pancan_with_tissue.index.map(tcga_types.map(lambda x: x.split("_")[0]))

    rmsd_pancan_with_tissue["seed"] = rmsd_pancan_with_tissue["seed"].astype(str).str.replace("gene_split_", "")
    rmsd_cols = [col for col in rmsd_pancan_with_tissue.columns if col.startswith('rmsd_')]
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

    return stats_long

def test_23_global(stats_long: pd.DataFrame):
    '''Significance test per seed (not per tissue) as Procrustes rotation is computed once per (seed, fold). Tissue is not independent for rotation. df: stats_long from prepare_data_23'''
    seed_overall = stats_long.groupby("seed")[["delta_standard", "delta_set2comp"]].mean()
    t_rot, p_rot = stats.ttest_rel(seed_overall["delta_standard"], seed_overall["delta_set2comp"])
    t_base, p_base = stats.ttest_1samp(seed_overall["delta_standard"], 0)

    results = {
        "rotation_vs_reconstruction": {"t": t_rot, "p": p_rot, "n": len(seed_overall)},
        "transform_vs_baseline": {"t": t_base, "p": p_base, "n": len(seed_overall)}}

    _, p_corrected, _, _ = multipletests([v["p"] for v in results.values()], method="holm")
    for k, p_adj in zip(results.keys(), p_corrected):
        results[k]["p_holm"] = p_adj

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

    tissue_f1 = df.groupby("tissue")["test_standard"].mean()
    tissues = tissue_f1.sort_values(ascending=False).index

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
            y = df[df["tissue"] == tissue]["rmsd_2raw_1embrotdec"]
            ax1.errorbar(x[i], y.mean(), yerr=y.std(), fmt="o", color=color_a, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        baseline_rmsd = df["rmsd_2raw_2embdec"].mean()
        ax1.axhline(y=baseline_rmsd, color=color_a, linestyle="--", linewidth=1.5, alpha=0.8, zorder=1)

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["delta_standard"]
            ax2.errorbar(x[i] - dodge, y.mean(), yerr=y.std(), fmt="D", color=color_b, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["delta_set2comp"]
            ax2.errorbar(x[i] + dodge, y.mean(), yerr=y.std(), fmt="^", color=color_c, markersize=3, capsize=2, linewidth=1.5, zorder=3)

        ax2.axhline(y=0, color="black", linestyle="--", linewidth=1.5, alpha=0.8, zorder=1)
        ax1.set_ylim(0.04, 0.1)
        ax2.set_ylim(-0.25, 0.15)

        boundaries = np.arange(len(tissues) + 1) - 0.5
        for ax in [ax1, ax2]:
            ax.set_axisbelow(True)
            ax.set_xlim(xlim)
            ax.set_xticks(boundaries, minor=True)
            ax.tick_params(axis="x", which="minor", length=0)
            ax.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)

        ax1.set_ylabel("Transform Error (Mean RMSD)", color=color_a, size=FS_TICK)
        ax1.tick_params(axis="y", labelcolor=color_a)
        ax1.yaxis.set_major_locator(MaxNLocator(prune="lower"))
        ax2.set_ylabel("Δ Subtype Recognition (Mean F1)", color="black", size=FS_TICK)
        ax2.tick_params(axis="y", labelcolor="black")
        set_ylabel_margin(ax1, PLOT_W, side="left")
        set_ylabel_margin(ax2, PLOT_W, side="left")
        ax2.yaxis.set_major_locator(MaxNLocator(prune="upper"))

        series_handles = [
            Line2D([0], [0], color=color_b, marker="D", markersize=5, linewidth=1.5, label="Transform"),
            Line2D([0], [0], color=color_c, marker="^", markersize=5, linewidth=1.5, label="Reconstruction"),
            Line2D([0], [0], color=color_a, marker="o", markersize=5, linewidth=1.5, label="Mean RMSD"),
            Line2D([0], [0], color="black", linestyle="--", linewidth=1.5, label="Mean F1"),
            Line2D([0], [0], color=color_a, linestyle="--", linewidth=1.5, label="Mean RMSD (Reconstruction)")]

        mean_f1 = tissue_f1.mean()
        cmap = colormaps["PuOr"]
        norm = Normalize(vmin=tissue_f1.min(), vmax=tissue_f1.max())

        for i, tissue in enumerate(tissues):
            ax3.add_patch(
                mpatches.Rectangle((i - 0.5, 0), 1, 1,facecolor=cmap(norm(tissue_f1[tissue])), linewidth=0.5,edgecolor="lightgrey"))
            
        ax3.set_xlim(xlim)
        ax3.set_ylim(0, 1)
        ax3.set_yticks([0.5])
        ax3.set_yticklabels(["Mean F1"], size=FS_TICK)
        ax3.tick_params(axis="y", length=0)
        ax3.set_xticks(boundaries, minor=True)
        ax3.tick_params(axis="x", which="minor", length=0)
        ax3.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)
        ax3.spines["top"].set_visible(False)
        ax2.spines["bottom"].set_visible(True)
        ax3.set_xticks(x)
        ax3.set_xticklabels(tissues, size=FS_TICK, rotation=90, ha="center")

        fig.legend(handles=series_handles, bbox_to_anchor=((lefts[0] + rights[0]) / 2, -0.25), loc="upper center",
                   ncol=5, frameon=True, edgecolor="black", facecolor="white")

        pos_top = ax1.get_position()
        pos_bot = ax3.get_position()
        cbar_width = cell_width_in / fig.get_size_inches()[0] # Same width as one per-tissue cell in the ax3 strip
        cbar_ax = fig.add_axes([pos_top.x1, pos_bot.y0, cbar_width, pos_top.y1 - pos_bot.y0])
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        max_f1 = tissue_f1.max()
        min_f1 = tissue_f1.min()
        cbar.ax.axhline(mean_f1, color="black", linewidth=2)
        cbar.ax.axhline(max_f1, color="black", linewidth=2)
        cbar.ax.axhline(min_f1, color="black", linewidth=2)
        trans = blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
        for val in tissue_f1.values:
            cbar.ax.plot([0, 0.2], [val, val], color="black", linewidth=1.0, alpha=0.6, transform=trans)

        pad_pts = plt.rcParams["ytick.major.pad"]
        offset_trans = offset_copy(trans, fig=fig, x=pad_pts, y=0, units="points")
        cbar.ax.text(1, mean_f1, f"{mean_f1:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.ax.text(1, max_f1, f"{max_f1:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.ax.text(1, min_f1, f"{min_f1:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.ax.tick_params(labelsize=FS_TICK)

        outfile_save(fig, outfile)

    return fig

def main():
    args = get_args()
    stats_long = prepare_data_23(dim=args.dim, resultsdir=args.resultsdir, savestats=args.savestats)
    create_figure_23(df = stats_long, outfile=args.outfile)

    if args.savestats:
        seed_overall, results = test_23_global(stats_long)
        results_df = pd.DataFrame([
            {"comparison": k, "t": v["t"], "p": v["p"], "p_holm": v["p_holm"], "n": v["n"]}
            for k, v in results.items()])
        results_df.to_csv("../benchmarking_stats/fig23_rmsd_recognition_by_cancer_global_test.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()
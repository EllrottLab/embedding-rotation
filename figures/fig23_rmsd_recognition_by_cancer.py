#!/usr/bin/env python3

import argparse
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.transforms import blended_transform_factory, offset_copy
from matplotlib.cm import ScalarMappable
from matplotlib import colormaps
sys.path.append(os.path.abspath(".."))
from notebooks.common import load_tcga_types, json_to_df, outfile_save, get_datatype_colors
import matplotlib.pyplot as plt
import urllib.request

def get_args():
    parser = argparse.ArgumentParser(description="Add Later")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("-r", "--resultsdir", type=str, default="../results", help="Directory containing json and tsv result files (Ex: ../results).")
    parser.add_argument("-o", "--outfile", type=str, default="../figures/fig23_rmsd_recognition_by_cancer.svg", help="Path to save the figure (default: None -> No Save).")
    parser.add_argument("-m", "--metric", type=str, default="f1", help="Metric to evaluate for recognition (Currently: f1, recall).")
    parser.add_argument("-s", "--s4path", type=str, default="../data/S4.csv", help="Path to Table S4 CSV (Ex: ../data/S4.csv).")
    parser.add_argument("--savestats", action="store_true", help="Save the combined stats dataframe (flag).")
    parser.add_argument("-p", "--panel", type=str, default="original", choices=["original", "top"], help="Which panel to orient x-axis grouping with: 'original' (Original Diagnosis) or 'top' (Top Data Type). Default: original.")
    return parser.parse_args()

def get_cancer_datatypes(s4path: str = "../data/S4.csv"):
    '''Returns a DataFrame joining Top Model Input Data Type and Original Data Type per TCGA cancer cohort.'''
    if not os.path.exists(s4path): # wget -O ../data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx # for file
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
    }  # Hyperlink to specific source figure -> https://www.sciencedirect.com/science/article/pii/S153561082400477X?via%3Dihub#fig4
    
    tcga = pd.DataFrame(load_tcga_types())["type"].values
    tcga = list(set([entry.split("_")[0] for entry in tcga]))

    S4 = pd.read_csv(s4path, header=1)
    S4 = S4[S4["Cancer Cohort"].isin(tcga)][["Cancer Cohort", "Top Model Input Data Type"]]

    original_df = (pd.DataFrame(original_diagnosis.items(), columns=["Cancer Cohort", "Original Data Type"])
                   .set_index("Cancer Cohort"))
    joined = S4.join(original_df, on="Cancer Cohort")

    missing = joined[joined["Original Data Type"].isna()]["Cancer Cohort"].tolist()
    if missing:
        raise ValueError(f"Missing original_diagnosis entries for: {missing}... Download with $ wget -O ../data/S4.xlsx https://ars.els-cdn.com/content/image/1-s2.0-S153561082400477X-mmc5.xlsx and re-run.")

    return joined

def prepare_data_23(
        dims:list = [1024],
        resultsdir:str = "../results",
        jsonbase:str = "tcga_genesplit",
        tsvbase:str = "tcga_genesplit_rmsd",
        metric:str = "f1",
        savestats:bool = False,
        rmsd_sort_col:str = "rmsd_2raw_1embrotdec",
        load_set1comp:bool = True):
    '''
    Prepares data for Figure 2.3. Returns a DataFrame of per-tissue delta metric and RMSD across dims.
        - resultsdir: Directory containing JSON and TSV outputs from Figure_1_pancan_performance.py
        - metric: Recognition metric to evaluate; "f1" or "recall" (default: "f1")
        - savestats: Save stats DataFrame as TSV (default: False)
    '''    
    if metric not in ["f1", "recall"]:
        raise ValueError("Invalid metric specified. Please select 'f1' or 'recall'.")

    all_dfs = []
    all_dfs_set1comp = []
    all_rmsd_dfs = []

    for dim in dims:
        df = json_to_df(f"{resultsdir}/{jsonbase}.{dim}.json")
        df["dim"] = dim
        all_dfs.append(df)

        if load_set1comp:
            df_s1c = json_to_df(f"{resultsdir}/{jsonbase}_set1comp.{dim}.json")
            df_s1c["dim"] = dim
            all_dfs_set1comp.append(df_s1c)

        rmsd_df = pd.read_csv(f"{resultsdir}/{tsvbase}.{dim}.tsv", sep="\t", index_col=0)
        rmsd_df["dim"] = dim
        all_rmsd_dfs.append(rmsd_df)

    def compute_delta(all_dfs_list):
        all_dfs_concat = pd.concat(all_dfs_list)
        all_dfs_concat.rename(columns={"cancer": "tissue"}, inplace=True)

        test_cols = [c for c in all_dfs_concat.columns if "test_per_class_" in c and "transfer" not in c and c.endswith(f"_{metric}")]
        transfer_cols = [c for c in all_dfs_concat.columns if "transfer_test_per_class_" in c and c.endswith(f"_{metric}")]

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

        test_long["subtype"] = test_long["subtype"].str.replace("test_per_class_", "").str.replace(f"_{metric}", "")
        test_long = test_long[["seed", "fold", "dim", "tissue", "subtype", "test"]]
        transfer_long["subtype"] = transfer_long["subtype"].str.replace("transfer_test_per_class_", "").str.replace(f"_{metric}", "")
        transfer_long = transfer_long[["seed", "fold", "dim", "tissue", "subtype", "trans"]]

        merged = test_long.merge(transfer_long, on=["seed", "fold", "dim", "tissue", "subtype"], how="inner")
        merged["delta"] = merged["trans"] - merged["test"]
        return merged.groupby(["tissue", "seed", "dim"])[["test", "trans", "delta"]].mean().reset_index()

    latentstats_long = compute_delta(all_dfs).rename(columns={"test": "test_standard", "trans": "trans_standard", "delta": "delta_standard"})

    raw_concat = pd.concat(all_dfs)
    raw_concat.rename(columns={"cancer": "tissue"}, inplace=True)
    ba_cols = [c for c in ["test_balanced", "transfer_test_balanced"] if c in raw_concat.columns]
    if ba_cols:
        ba_summary = raw_concat.groupby(["tissue", "seed", "dim"])[ba_cols].mean().reset_index()
        latentstats_long = latentstats_long.merge(ba_summary, on=["tissue", "seed", "dim"], how="left")

    if load_set1comp:
        latentstats_set1comp = compute_delta(all_dfs_set1comp)[["tissue", "seed", "dim", "delta"]].rename(columns={"delta": "delta_set1comp"})
        latentstats_long = latentstats_long.merge(latentstats_set1comp, on=["tissue", "seed", "dim"], how="left")

    rmsd_df = pd.concat(all_rmsd_dfs)
    rmsd_df.set_index("sample", inplace=True)

    tcga_types = load_tcga_types()
    pancan_samples = tcga_types.index.intersection(rmsd_df.index)
    rmsd_pancan = rmsd_df.loc[rmsd_df.index.isin(pancan_samples)]
    rmsd_pancan_with_tissue = rmsd_pancan.copy()
    rmsd_pancan_with_tissue["tissue"] = rmsd_pancan_with_tissue.index.map(tcga_types.map(lambda x: x.split("_")[0]))

    rmsd_pancan_with_tissue["seed"] = rmsd_pancan_with_tissue["seed"].astype(str).str.replace("gene_split_", "")
    rmsd_cols = [col for col in rmsd_pancan_with_tissue.columns if col.startswith('rmsd_')]
    rmsd_pancan_with_tissue = rmsd_pancan_with_tissue.groupby(['tissue','seed','dim'])[rmsd_cols].agg(lambda x: np.sqrt((x.values ** 2).mean())).reset_index()

    stats_long = latentstats_long.merge(rmsd_pancan_with_tissue, on=["seed", "dim", "tissue"], how="inner").sort_values([rmsd_sort_col], ascending=True).reset_index(drop=True)

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        stats_long.to_csv("../benchmarking_stats/fig23_rmsd_recognition_by_cancer_stats.tsv", sep="\t", index=False)

    return stats_long

def create_figure_23(
        df: pd.DataFrame,
        metric: str = "f1",
        outfile = None, #"../figures/fig23_rmsd_recognition_by_cancer.svg",
        color_a = "#d62728",
        color_b = "#1f77b4",
        color_c = "#2ca02c",
        panel: str = "original"):

    '''
    Creates a stacked subplot of per-cancer delta recognition and RMSD as described in README.md 2.3.
        - df: DataFrame from prepare_data_23 (stats_long)
        - metric: Metric label for y-axis (default: "f1")
        - panel: X-axis grouping; "original" (Original Diagnosis) or "top" (Top Data Type In Prediction Tasks) (default: "original")
        - outfile: Path to save figure (default: None -> No Save)
    '''
    datatype_colors = get_datatype_colors()

    FS_LABEL  = 11
    FS_TICK   = 10
    FS_LEGEND = 9

    tissue_rmsd = df.groupby("tissue")["rmsd_2raw_1embrotdec"].mean()

    joined = get_cancer_datatypes()
    j = joined.set_index("Cancer Cohort")
    tissue_df = pd.DataFrame({"rmsd": tissue_rmsd})
    tissue_df["orig_diag"] = tissue_df.index.map(j["Original Data Type"])
    tissue_df["top_diag"] = tissue_df.index.map(j["Top Model Input Data Type"])
    sort_col = "top_diag" if panel == "top" else "orig_diag"
    tissues = tissue_df.sort_values([sort_col, "rmsd"]).index

    x = np.arange(len(tissues))
    xlim = (-0.5, len(tissues) - 0.5)

    with plt.rc_context({"font.family": "sans-serif", "font.size": FS_TICK}):
        fig, axes = plt.subplots(
            5, 1, figsize=(10, 6.7), sharex=True,
            gridspec_kw={"height_ratios": [1.2, 1.2, 0.35, 0.35, 0.35], "hspace": 0})
        ax1, ax2, ax3, ax4, ax5 = axes
        fig.subplots_adjust(top=0.97, right=0.88)

        # Rescale the strip rows (ax3-ax5) so each per-tissue cell is square
        fig.canvas.draw()
        to_inches = fig.dpi_scale_trans.inverted()
        cell_width_in = ax1.get_window_extent().transformed(to_inches).width / len(tissues)
        total_height_in = sum(ax.get_window_extent().transformed(to_inches).height for ax in axes)
        k = cell_width_in / total_height_in
        strip_ratio = 2.4 * k / (1 - 3 * k)
        gs = ax1.get_gridspec()
        gs.set_height_ratios([1.2, 1.2, strip_ratio, strip_ratio, strip_ratio])
        bottoms, tops, lefts, rights = gs.get_grid_positions(fig)
        for i, ax in enumerate(axes):
            ax.set_position([lefts[0], bottoms[i], rights[0] - lefts[0], tops[i] - bottoms[i]])

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["delta_standard"]
            ax1.scatter(np.full(len(y), x[i]), y, alpha=0.3, color=color_b, s=7)
            ax1.hlines(y.mean(), x[i] - 0.5, x[i] + 0.5, colors=color_b, linewidth=3)

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["delta_set1comp"]
            ax1.scatter(np.full(len(y), x[i]), y, alpha=0.3, color=color_c, s=7)
            ax1.hlines(y.mean(), x[i] - 0.5, x[i] + 0.5, colors=color_c, linewidth=3)

        ax1.axhline(y=0, color="black", linestyle="--", linewidth=1.5, alpha=0.8)

        for i, tissue in enumerate(tissues):
            y = df[df["tissue"] == tissue]["rmsd_2raw_1embrotdec"]
            ax2.scatter(np.full(len(y), x[i]), y, alpha=0.3, color=color_a, s=7)
            ax2.hlines(y.mean(), x[i] - 0.5, x[i] + 0.5, colors=color_a, linewidth=3)

        baseline_rmsd = df["rmsd_2raw_2embdec"].mean()
        ax2.axhline(y=baseline_rmsd, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)

        ax1.set_ylim(-0.6, 0.1)
        ax2.set_ylim(0.04, 0.12)

        boundaries = np.arange(len(tissues) + 1) - 0.5
        for ax in [ax1, ax2]:
            ax.set_axisbelow(True)
            ax.set_xlim(xlim)
            ax.set_xticks(boundaries, minor=True)
            ax.tick_params(axis="x", which="minor", length=0)
            ax.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)


        ax1.set_ylabel(f"Δ Mean {metric.upper()}", color="black", size=FS_LABEL)
        ax1.tick_params(axis="y", labelcolor="black", labelsize=FS_TICK)
        ax2.set_ylabel("Mean RMSD", color=color_a, size=FS_LABEL)
        ax2.tick_params(axis="y", labelcolor=color_a, labelsize=FS_TICK)

        series_handles = [
            Line2D([0], [0], color=color_b, linewidth=3, label="Set1 Projected to Set2"),
            Line2D([0], [0], color=color_c, linewidth=3, label="Set1 Reconstructed (No Rot.)"),
            Line2D([0], [0], color=color_a, linewidth=3, label="Mean RMSD"),
        ]

        for strip_ax, ylabel, col in [
            (ax3, "Top\nPerforming", "Top Model Input Data Type"),
            (ax4, "Diagnosis",       "Original Data Type"),
        ]:
            for i, tissue in enumerate(tissues):
                dt = j.loc[tissue, col] if tissue in j.index else "Other"
                strip_ax.add_patch(
                    mpatches.Rectangle((i - 0.5, 0), 1, 1,
                                       color=datatype_colors.get(dt, "#000000ff"), linewidth=0.5,
                                       edgecolor="black"))
            strip_ax.set_xlim(xlim)
            strip_ax.set_ylim(0, 1)
            strip_ax.set_yticks([0.5])
            strip_ax.set_yticklabels([ylabel], size=FS_LEGEND)
            strip_ax.tick_params(axis="y", length=0)
            strip_ax.tick_params(axis="x", which="minor", length=0)
            strip_ax.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)
            strip_ax.spines["top"].set_visible(False)

        # Mean F1 heatmap strip: shows the achievable performance level (test_standard)
        # per tissue, so a near-zero delta can be read as "robust" vs. "floor effect".
        tissue_f1 = df.groupby("tissue")["test_standard"].mean()
        mean_f1 = tissue_f1.mean()
        cmap = colormaps["coolwarm"]
        norm = Normalize(vmin=tissue_f1.min(), vmax=tissue_f1.max())

        for i, tissue in enumerate(tissues):
            ax5.add_patch(
                mpatches.Rectangle((i - 0.5, 0), 1, 1,
                                   color=cmap(norm(tissue_f1[tissue])), linewidth=0.5,
                                   edgecolor="black"))
        ax5.set_xlim(xlim)
        ax5.set_ylim(0, 1)
        ax5.set_yticks([0.5])
        ax5.set_yticklabels([f"Mean {metric.upper()}"], size=FS_LEGEND)
        ax5.tick_params(axis="y", length=0)
        ax5.set_xticks(boundaries, minor=True)
        ax5.tick_params(axis="x", which="minor", length=0)
        ax5.grid(axis="x", which="minor", color="lightgrey", linewidth=0.5)
        ax5.spines["top"].set_visible(False)

        ax2.spines["bottom"].set_visible(True)
        ax3.spines["bottom"].set_visible(True)
        ax3.spines["top"].set_visible(False)
        ax4.spines["bottom"].set_visible(True)
        ax4.spines["top"].set_visible(False)

        ax5.set_xticks(x)
        ax5.set_xticklabels(tissues, size=FS_TICK, rotation=45, ha="right")

        all_dt = set(j["Top Model Input Data Type"]) | set(j["Original Data Type"])
        type_patches = [mpatches.Patch(color=datatype_colors[dt], label=dt)
                        for dt in sorted(all_dt) if dt in datatype_colors]

        type_leg = fig.legend(handles=type_patches, bbox_to_anchor=(0.3, -0.02), loc="upper center",
                              fontsize=FS_LEGEND, title="Data Type", title_fontsize=FS_LEGEND,
                              ncol=2, frameon=False)
        fig.add_artist(type_leg)
        fig.legend(handles=series_handles, bbox_to_anchor=(0.78, -0.02), loc="upper center",
                   fontsize=FS_LEGEND, title="Series", title_fontsize=FS_LEGEND, frameon=False)

        # Full-height colorbar for the Mean F1 strip, with a marker at the unweighted mean
        pos_top = ax1.get_position()
        pos_bot = ax5.get_position()
        cbar_ax = fig.add_axes([pos_top.x1 + 0.02, pos_bot.y0, 0.02, pos_top.y1 - pos_bot.y0])
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.ax.axhline(mean_f1, color="black", linewidth=2)
        trans = blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
        for val in tissue_f1.values:
            cbar.ax.plot([0, 0.2], [val, val], color="black", linewidth=0.8, alpha=0.6, transform=trans)
        pad_pts = plt.rcParams["ytick.major.pad"]
        offset_trans = offset_copy(trans, fig=fig, x=pad_pts, y=0, units="points")
        cbar.ax.text(1, mean_f1, f"{mean_f1:.2f}", transform=offset_trans, va="center", ha="left", fontsize=FS_TICK)
        cbar.set_label(f"Mean {metric.upper()}", size=FS_LABEL)
        cbar.ax.tick_params(labelsize=FS_TICK)

        outfile_save(fig, outfile)

    return fig

def main():
    args = get_args()
    stats_long = prepare_data_23(dims=args.dims, resultsdir=args.resultsdir, metric=args.metric, savestats=args.savestats)
    create_figure_23(df = stats_long, outfile=args.outfile, metric=args.metric, panel=args.panel)

if __name__ == "__main__":
    main()
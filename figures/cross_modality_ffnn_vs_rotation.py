#!/usr/bin/env python

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import os
import sys
sys.path.append(os.path.abspath(".."))
from common import outfile_save, outfile_arg, pad_canvas_for_legend, get_plot_options, set_ylabel_margin, fmt_num, print_header, print_table

def get_args():
    parser = argparse.ArgumentParser(description="Generates FFNN vs Rotation cross-modality comparison figure (curve). ")
    parser.add_argument("-r", "--resultsdir", default = "../results/cross_modality/", help = "Path for results directory (Default: '../results/cross_modality/').")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default="./svgs/cross_modality_ffnn_vs_rotation.svg", help="Output path for figure, _ba and _rmsd are appended (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the comparison stats as TSV (flag).")
    parser.add_argument("-a", "--rotanchors", type=int, default=400, help="Anchor count to report Rotation stats at (Default: 400).")
    parser.add_argument("-f", "--ffnnanchors", type=int, default=4000, help="Anchor count to report FFNN stats at (Default: 4000).")  # Should probably be cut and set to max
    return parser.parse_args()

def find_intersection(x_vals, y1, y2):
    '''First point where curve y1 crosses y2, linearly interpolated between the bracketing samples.'''
    diff = np.array(y1) - np.array(y2)
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) == 0:
        return None
    i = sign_changes[0]
    frac = diff[i] / (diff[i] - diff[i + 1])
    x_cross = x_vals[i] + frac * (x_vals[i + 1] - x_vals[i])
    y_cross = y1[i] + frac * (y1[i + 1] - y1[i])
    return x_cross, y_cross

def mean_se(seed_series, by=None):
    '''Returns (mean, se) across seeds, optionally grouped by `by` (e.g. "num_anchors").'''
    grouped = seed_series.groupby(by) if by else seed_series
    stats = grouped.agg(["mean", "std", "count"])
    return stats["mean"], stats["std"] / np.sqrt(stats["count"])

def render_ffnn_comparison(resultsdir, metric, ylabel, outfile, rot_anchors, ffnn_anchors, savestats=False, panel_height=1.85):
    '''Builds the 2-panel (RNA->RPPA, RPPA->RNA) Rotation-vs-FFNN comparison figure for one metric column.
    panel_height: target height (inches) of each of the 2 panels.'''
    color_rot = "#1f77b4"
    color_nn  = "#f669b3"
    color_bm  = "#000000"

    FS_LABEL  = plt.rcParams["axes.labelsize"]
    FS_TITLE  = plt.rcParams["axes.titlesize"]
    FS_TICK   = plt.rcParams["xtick.labelsize"]

    rppa_rot = pd.read_csv(f"{resultsdir}/stats.rppa_rot.tsv", sep="\t")
    rna_rot  = pd.read_csv(f"{resultsdir}/stats.rna_rot.tsv", sep="\t")
    rppa_nn  = pd.read_csv(f"{resultsdir}/stats.rppa_nn.tsv", sep="\t")
    rna_nn   = pd.read_csv(f"{resultsdir}/stats.rna_nn.tsv", sep="\t")
    rppa_rot_nd = pd.read_csv(f"{resultsdir}/stats.rppa_rot_nodecode.tsv", sep="\t")
    rna_rot_nd  = pd.read_csv(f"{resultsdir}/stats.rna_rot_nodecode.tsv", sep="\t")
    rppa_nn_nd  = pd.read_csv(f"{resultsdir}/stats.rppa_nn_nodecode.tsv", sep="\t")
    rna_nn_nd   = pd.read_csv(f"{resultsdir}/stats.rna_nn_nodecode.tsv", sep="\t")

    nn_by_anchors = "num_anchors" in rppa_nn.columns # if num_anchors in columns, nn is per anchor count.

    rppa_rot_seed = rppa_rot.groupby(["num_anchors", "seed"])[metric].mean()
    rna_rot_seed  = rna_rot.groupby(["num_anchors", "seed"])[metric].mean()
    rppa_rot_mean, rppa_rot_se = mean_se(rppa_rot_seed, by="num_anchors")
    rna_rot_mean,  rna_rot_se  = mean_se(rna_rot_seed, by="num_anchors")
    rppa_rot_nd_seed = rppa_rot_nd.groupby(["num_anchors", "seed"])[metric].mean()
    rna_rot_nd_seed  = rna_rot_nd.groupby(["num_anchors", "seed"])[metric].mean()
    rppa_rot_nd_mean, rppa_rot_nd_se = mean_se(rppa_rot_nd_seed, by="num_anchors")
    rna_rot_nd_mean,  rna_rot_nd_se  = mean_se(rna_rot_nd_seed, by="num_anchors")

    if nn_by_anchors:
        rppa_nn_seed = rppa_nn.groupby(["num_anchors", "seed"])[metric].mean()
        rna_nn_seed  = rna_nn.groupby(["num_anchors", "seed"])[metric].mean()
        rppa_nn_mean, rppa_nn_se = mean_se(rppa_nn_seed, by="num_anchors")
        rna_nn_mean,  rna_nn_se  = mean_se(rna_nn_seed, by="num_anchors")
        rppa_nn_nd_seed = rppa_nn_nd.groupby(["num_anchors", "seed"])[metric].mean()
        rna_nn_nd_seed  = rna_nn_nd.groupby(["num_anchors", "seed"])[metric].mean()
        rppa_nn_nd_mean, rppa_nn_nd_se = mean_se(rppa_nn_nd_seed, by="num_anchors")
        rna_nn_nd_mean,  rna_nn_nd_se  = mean_se(rna_nn_nd_seed, by="num_anchors")
    else:
        rppa_nn_seed = rppa_nn.groupby("seed")[metric].mean()
        rna_nn_seed  = rna_nn.groupby("seed")[metric].mean()
        rppa_nn_mean, rppa_nn_se = mean_se(rppa_nn_seed)
        rna_nn_mean,  rna_nn_se  = mean_se(rna_nn_seed)
        rppa_nn_nd_seed = rppa_nn_nd.groupby("seed")[metric].mean()
        rna_nn_nd_seed  = rna_nn_nd.groupby("seed")[metric].mean()
        rppa_nn_nd_mean, rppa_nn_nd_se = mean_se(rppa_nn_nd_seed)
        rna_nn_nd_mean,  rna_nn_nd_se  = mean_se(rna_nn_nd_seed)

    rppa_floor = rna_floor = None
    rppa_baseline = rna_baseline = rppa_baseline_se = rna_baseline_se = None
    rppa_baseline_nd = rna_baseline_nd = rppa_baseline_nd_se = rna_baseline_nd_se = None
    if metric == "ba": # No equivalent RMSD benchmark, since it isn't pertinent to FFNN
        rppa_bm  = pd.read_csv(f"{resultsdir}/stats.rppa_benchmark.tsv", sep="\t")
        rna_bm   = pd.read_csv(f"{resultsdir}/stats.rna_benchmark.tsv", sep="\t")
        rppa_bm_seed = rppa_bm.groupby("seed")["ba"].mean()
        rna_bm_seed  = rna_bm.groupby("seed")["ba"].mean()
        rppa_floor = rppa_bm_seed.mean()
        rna_floor  = rna_bm_seed.mean()
        rppa_baseline, rppa_baseline_se = rppa_bm_seed.mean(), rppa_bm_seed.std(ddof=1) / np.sqrt(len(rppa_bm_seed))
        rna_baseline,  rna_baseline_se  = rna_bm_seed.mean(),  rna_bm_seed.std(ddof=1) / np.sqrt(len(rna_bm_seed))
        rppa_bm_nd_seed = pd.read_csv(f"{resultsdir}/stats.rppa_benchmark_nodecode.tsv", sep="\t").groupby("seed")["ba"].mean() # No-decode ceiling (classifier on the target embedding)
        rna_bm_nd_seed  = pd.read_csv(f"{resultsdir}/stats.rna_benchmark_nodecode.tsv", sep="\t").groupby("seed")["ba"].mean()
        rppa_baseline_nd, rppa_baseline_nd_se = rppa_bm_nd_seed.mean(), rppa_bm_nd_seed.std(ddof=1) / np.sqrt(len(rppa_bm_nd_seed))
        rna_baseline_nd,  rna_baseline_nd_se  = rna_bm_nd_seed.mean(),  rna_bm_nd_seed.std(ddof=1) / np.sqrt(len(rna_bm_nd_seed))

    anchors = sorted(rppa_rot_seed.index.get_level_values("num_anchors").unique())
    rppa_rot_corr_mean, rppa_rot_corr_se = mean_se(rppa_rot.groupby(["num_anchors", "seed"])["corr"].mean(), by="num_anchors")
    rna_rot_corr_mean,  rna_rot_corr_se  = mean_se(rna_rot.groupby(["num_anchors", "seed"])["corr"].mean(), by="num_anchors")

    if nn_by_anchors:
        rppa_nn_corr_mean, rppa_nn_corr_se = mean_se(rppa_nn.groupby(["num_anchors", "seed"])["corr"].mean(), by="num_anchors")
        rna_nn_corr_mean,  rna_nn_corr_se  = mean_se(rna_nn.groupby(["num_anchors", "seed"])["corr"].mean(), by="num_anchors")
    else:
        rppa_nn_corr_mean, rppa_nn_corr_se = mean_se(rppa_nn.groupby("seed")["corr"].mean())
        rna_nn_corr_mean,  rna_nn_corr_se  = mean_se(rna_nn.groupby("seed")["corr"].mean())

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        rows = []
        for direction, rot_m, rot_se, nn_m, nn_se, rot_nd_m, rot_nd_se, nn_nd_m, nn_nd_se, floor_val, rot_c, rot_c_se, nn_c, nn_c_se in [
            ("rna_to_rppa", rppa_rot_mean, rppa_rot_se, rppa_nn_mean, rppa_nn_se, rppa_rot_nd_mean, rppa_rot_nd_se, rppa_nn_nd_mean, rppa_nn_nd_se, rppa_floor, rppa_rot_corr_mean, rppa_rot_corr_se, rppa_nn_corr_mean, rppa_nn_corr_se),
            ("rppa_to_rna", rna_rot_mean, rna_rot_se, rna_nn_mean, rna_nn_se, rna_rot_nd_mean, rna_rot_nd_se, rna_nn_nd_mean, rna_nn_nd_se, rna_floor, rna_rot_corr_mean, rna_rot_corr_se, rna_nn_corr_mean, rna_nn_corr_se)]:
            for a in anchors:
                row = {
                    "direction": direction, "num_anchors": a,
                    f"rotation_{metric}": rot_m[a], f"rotation_{metric}_se": rot_se[a],
                    f"ffnn_{metric}": nn_m[a] if nn_by_anchors else float(nn_m),
                    f"ffnn_{metric}_se": nn_se[a] if nn_by_anchors else float(nn_se),
                    f"rotation_{metric}_embedding": rot_nd_m[a], f"rotation_{metric}_embedding_se": rot_nd_se[a],
                    f"ffnn_{metric}_embedding": nn_nd_m[a] if nn_by_anchors else float(nn_nd_m),
                    f"ffnn_{metric}_embedding_se": nn_nd_se[a] if nn_by_anchors else float(nn_nd_se),
                    "rotation_corr": rot_c[a], "rotation_corr_se": rot_c_se[a],
                    "ffnn_corr": nn_c[a] if nn_by_anchors else float(nn_c),
                    "ffnn_corr_se": nn_c_se[a] if nn_by_anchors else float(nn_c_se)}
                if floor_val is not None:
                    row[f"floor_{metric}"] = floor_val
                rows.append(row)
        pd.DataFrame(rows).to_csv(f"../benchmarking_stats/cross_modality_ffnn_vs_rotation_{metric}_stats.tsv", sep="\t", index=False)
        print(f"Saved ../benchmarking_stats/cross_modality_ffnn_vs_rotation_{metric}_stats.tsv")

    all_vals = pd.concat([rppa_rot_seed, rna_rot_seed, rppa_nn_seed, rna_nn_seed,
                           rppa_rot_nd_seed, rna_rot_nd_seed, rppa_nn_nd_seed, rna_nn_nd_seed])
    #ymin = all_vals.min()
    ymin = 0 # Set min to 0 for now
    floor_vals = [v for v in (rppa_floor, rna_floor) if v is not None]
    ymax = max([all_vals.max()] + floor_vals)
    pad = (ymax - ymin) * 0.05
    ylims = (ymin - pad, ymax + pad)

    opts = get_plot_options()
    MARGIN = opts["ylabel_margin"]
    PLOT_H = panel_height
    PANEL_W = PLOT_H  # square panels
    BASE_W, BASE_H = MARGIN + 2 * PANEL_W, PLOT_H
    fig, (ax_rppa, ax_rna) = plt.subplots(1, 2, figsize=(BASE_W, BASE_H), sharey=True, gridspec_kw={"wspace": 0})
    fig.subplots_adjust(left=MARGIN / BASE_W, right=1.0, top=1.0, bottom=0.0)

    reported_rows = []
    summary_rows = []
    crossover_rows = []
    metric_label = "BA" if metric == "ba" else "RMSD" # Legend suffix, e.g. "Rotation (Mean BA)"
    for ax,rot_mean, rot_se, nn_mean, nn_se, rot_nd_mean, rot_nd_se, nn_nd_mean, nn_nd_se, floor_val, baseline_val, baseline_se, baseline_nd_val, baseline_nd_se, rot_c, rot_c_se, nn_c, nn_c_se, direction, title in [
        (ax_rppa, rppa_rot_mean, rppa_rot_se, rppa_nn_mean, rppa_nn_se, rppa_rot_nd_mean, rppa_rot_nd_se, rppa_nn_nd_mean, rppa_nn_nd_se, rppa_floor, rppa_baseline, rppa_baseline_se, rppa_baseline_nd, rppa_baseline_nd_se, rppa_rot_corr_mean, rppa_rot_corr_se, rppa_nn_corr_mean, rppa_nn_corr_se, "rna_to_rppa", "RNA to RPPA"),
        (ax_rna,  rna_rot_mean,  rna_rot_se,  rna_nn_mean,  rna_nn_se,  rna_rot_nd_mean,  rna_rot_nd_se,  rna_nn_nd_mean,  rna_nn_nd_se,  rna_floor,  rna_baseline,  rna_baseline_se,  rna_baseline_nd,  rna_baseline_nd_se,  rna_rot_corr_mean,  rna_rot_corr_se,  rna_nn_corr_mean,  rna_nn_corr_se,  "rppa_to_rna", "RPPA to RNA")]:

        rot_at_rot_anchors = rot_mean[rot_anchors]
        rot_se_at_rot_anchors = rot_se[rot_anchors]
        rot_corr_at_rot_anchors = rot_c[rot_anchors]
        rot_corr_se_at_rot_anchors = rot_c_se[rot_anchors]
        nn_at_ffnn_anchors = nn_mean[ffnn_anchors] if nn_by_anchors else float(nn_mean)
        nn_se_at_ffnn_anchors = nn_se[ffnn_anchors] if nn_by_anchors else float(nn_se)
        nn_corr_at_ffnn_anchors = nn_c[ffnn_anchors] if nn_by_anchors else float(nn_c)
        nn_corr_se_at_ffnn_anchors = nn_c_se[ffnn_anchors] if nn_by_anchors else float(nn_c_se)

        summary_rows.append([title, "rotation", rot_anchors, fmt_num(rot_at_rot_anchors), fmt_num(rot_se_at_rot_anchors), fmt_num(rot_corr_at_rot_anchors), fmt_num(rot_corr_se_at_rot_anchors)])
        summary_rows.append([title, "FFNN", ffnn_anchors, fmt_num(nn_at_ffnn_anchors), fmt_num(nn_se_at_ffnn_anchors), fmt_num(nn_corr_at_ffnn_anchors), fmt_num(nn_corr_se_at_ffnn_anchors)])
        if baseline_val is not None:
            summary_rows.append([title, "baseline", "-", fmt_num(baseline_val), fmt_num(baseline_se), "-", "-"])

        reported_row = {
            "direction": direction, "metric": metric,
            "rotation_anchors": rot_anchors, f"rotation_{metric}": rot_at_rot_anchors, f"rotation_{metric}_se": rot_se_at_rot_anchors,
            "rotation_corr": rot_corr_at_rot_anchors, "rotation_corr_se": rot_corr_se_at_rot_anchors,
            "ffnn_anchors": ffnn_anchors, f"ffnn_{metric}": nn_at_ffnn_anchors, f"ffnn_{metric}_se": nn_se_at_ffnn_anchors,
            "ffnn_corr": nn_corr_at_ffnn_anchors, "ffnn_corr_se": nn_corr_se_at_ffnn_anchors}
        if baseline_val is not None:
            reported_row[f"baseline_{metric}"] = baseline_val
            reported_row[f"baseline_{metric}_se"] = baseline_se
            reported_row[f"baseline_{metric}_embedding"] = baseline_nd_val
            reported_row[f"baseline_{metric}_embedding_se"] = baseline_nd_se

        # Crossover: first point where the (decoded) rotation and FFNN mean curves cross, linearly interpolated between the
        # bracketing tested anchor counts (the point annotated on the BA figure). NaN if they do not cross in the tested range.
        nn_y = nn_mean.loc[anchors].values if nn_by_anchors else np.full(len(anchors), nn_mean)
        crossing = find_intersection(anchors, rot_mean.loc[anchors].values, nn_y)
        reported_row["crossover_anchors"] = crossing[0] if crossing is not None else np.nan
        reported_row[f"crossover_{metric}"] = crossing[1] if crossing is not None else np.nan
        reported_rows.append(reported_row)

        ax.plot(anchors, rot_mean.loc[anchors], color=color_rot, linewidth=1.5, zorder=5, label="Rotation (Input)")
        ax.fill_between(anchors, (rot_mean - rot_se).loc[anchors], (rot_mean + rot_se).loc[anchors], color=color_rot, alpha=0.2, edgecolor="none", zorder=3)

        if nn_by_anchors:
            ax.plot(anchors, nn_mean.loc[anchors], color=color_nn, linewidth=1.5, zorder=5, label="FFNN (Input)")
            ax.fill_between(anchors, (nn_mean - nn_se).loc[anchors], (nn_mean + nn_se).loc[anchors], color=color_nn, alpha=0.2, edgecolor="none", zorder=3)
        else:
            ax.axhline(y=nn_mean, color=color_nn, linewidth=1.5, zorder=5, label="FFNN (Input)")
            ax.axhspan(nn_mean - nn_se, nn_mean + nn_se, color=color_nn, alpha=0.2, edgecolor="none", zorder=3)

        ax.plot(anchors, rot_nd_mean.loc[anchors], color=color_rot, linewidth=1.5, linestyle=":", zorder=5, label="Rotation (Embedding)")
        ax.fill_between(anchors, (rot_nd_mean - rot_nd_se).loc[anchors], (rot_nd_mean + rot_nd_se).loc[anchors], color=color_rot, alpha=0.2, edgecolor="none", zorder=3)

        if nn_by_anchors:
            ax.plot(anchors, nn_nd_mean.loc[anchors], color=color_nn, linewidth=1.5, linestyle=":", zorder=5, label="FFNN (Embedding)")
            ax.fill_between(anchors, (nn_nd_mean - nn_nd_se).loc[anchors], (nn_nd_mean + nn_nd_se).loc[anchors], color=color_nn, alpha=0.2, edgecolor="none", zorder=3)
        else:
            ax.axhline(y=nn_nd_mean, color=color_nn, linewidth=1.5, linestyle=":", zorder=5, label="FFNN (Embedding)")
            ax.axhspan(nn_nd_mean - nn_nd_se, nn_nd_mean + nn_nd_se, color=color_nn, alpha=0.2, edgecolor="none", zorder=3)

        if floor_val is not None:
            ax.axhline(y=floor_val, color=color_bm, linewidth=1.5, linestyle="--", alpha=0.5, zorder=1, label="Native Baseline (Mean BA)")

        if metric == "ba":
            if crossing is not None:
                x_cross, y_cross = crossing
                ax.scatter([x_cross], [y_cross], color="black", s=25, zorder=6, edgecolor="white", linewidth=0.8)
                ax.annotate(f"n={x_cross:.0f}", xy=(x_cross, y_cross), xytext=(0, -12),
                            textcoords="offset points", ha="center", va="top", fontsize=FS_TICK, zorder=6)
                crossover_rows.append([title, f"{x_cross:.0f} anchors, BA {y_cross:.3f}; rotation higher below"])
            else:
                crossover_rows.append([title, "none in tested range"])

        ax.set_ylim(ylims)
        if ax is ax_rppa:
            ax.set_ylabel(ylabel, fontsize=FS_LABEL)
        else:
            ax.tick_params(labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=FS_TITLE)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.tick_params(axis="x", labelrotation=90)
        ax.set_xticks(range(0, 5001, 1000))
        ax.grid(axis="y", color="lightgrey", alpha=0.5)

    print_header(f"cross_modality_ffnn_vs_rotation  rotation vs FFNN, {metric_label}", unit="seed", spread="SE")
    print_table(["direction", "method", "anchors", metric_label, "SE", "corr", "SE"], summary_rows)
    if crossover_rows:
        print("crossover (rotation BA = FFNN BA)")
        width = max(len(t) for t, _ in crossover_rows)
        for t, msg in crossover_rows:
            print(f"  {t:<{width}}  {msg}")
        print()

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        pd.DataFrame(reported_rows).to_csv(f"../results/reported_stats/cross_modality_ffnn_vs_rotation_{metric}_summary.tsv", sep="\t", index=False)
        print(f"Saved ../results/reported_stats/cross_modality_ffnn_vs_rotation_{metric}_summary.tsv")

    ax_rppa.yaxis.set_major_formatter(FormatStrFormatter("%.2f")) # Shared y (sharey), matches the 2-decimal ticks of the other figures
    ax_rppa.set_xlabel("Anchors or Training Set Size", fontsize=FS_LABEL, x=1.0) # x=1.0 centers it under both panels (shared edge)
    set_ylabel_margin(ax_rppa, PANEL_W, side="left")

    # Single shared legend below the x label (both panels have identical entries), anchored to ax_rppa so it survives pad_canvas_for_legend
    fig.canvas.draw()
    xlabel_bottom_px = ax_rppa.xaxis.label.get_window_extent(fig.canvas.get_renderer()).y0
    legend_top = ax_rppa.transAxes.inverted().transform((0, xlabel_bottom_px))[1]
    handles, labels = ax_rppa.get_legend_handles_labels()
    order = [i for i, l in enumerate(labels) if not l.startswith("FFNN")] + [i for i, l in enumerate(labels) if l.startswith("FFNN")] # Column-major fill: Rotation (+ baseline) left, FFNN right
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", bbox_to_anchor=(1.0, legend_top),
               bbox_transform=ax_rppa.transAxes, ncol=2, frameon=True, edgecolor="black", facecolor="white")
    pad_canvas_for_legend(fig, BASE_W, BASE_H)

    outfile_save(fig, outfile, bbox_inches=None)
    return fig

def create_figure(resultsdir, outfile, rot_anchors=400, ffnn_anchors=4000, savestats=False, panel_height=1.85):
    if resultsdir is None:
        resultsdir = "../results/cross_modality/"

    ba_outfile = outfile
    rmsd_outfile = outfile
    if outfile is not None:
        base, ext = os.path.splitext(outfile)
        ba_outfile = f"{base}_ba{ext}"
        rmsd_outfile = f"{base}_rmsd{ext}"
    fig_ba = render_ffnn_comparison(resultsdir, "ba", "Subtype Recognition (BA)", ba_outfile, rot_anchors, ffnn_anchors, savestats, panel_height=panel_height)
    fig_rmsd = render_ffnn_comparison(resultsdir, "rmsd", "Transform Error (RMSD)", rmsd_outfile, rot_anchors, ffnn_anchors, savestats, panel_height=panel_height)

    return fig_ba, fig_rmsd

def main():
    args = get_args()
    create_figure(resultsdir=args.resultsdir, outfile=args.outfile, rot_anchors=args.rotanchors, ffnn_anchors=args.ffnnanchors, savestats=args.savestats)

if __name__ == "__main__":
    main()
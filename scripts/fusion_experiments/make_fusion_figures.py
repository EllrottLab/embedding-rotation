#!/usr/bin/env python

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Headless + private font cache (safe on login/compute nodes).
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_fusion_experiments")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
BLUE = "#2a78d6"       # highlighted set (meth > RNA)
GRAY = "#a8a79f"       # the complement / context
RED = "#e34948"        # a step that hurts
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
GOOD = "#006300"

LBL_WIN = "meth > RNA (native)"
LBL_REST = "meth ≤ RNA (native)"
RNA_STACK = ("rna", "reference", "stacked_lr")


def style(dpi):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": dpi,
        "figure.dpi": 150,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 9,
        "legend.frameon": False,
    })


def get_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir",
                        help="Directory containing fold_metrics.tsv and native_summary.tsv.")
    parser.add_argument("--fold-metrics", help="Override the fold_metrics.tsv path.")
    parser.add_argument("--native-summary", help="Override the native_summary.tsv path.")
    parser.add_argument("--outdir", required=True, help="Where the PNG/CSV pairs are written.")
    parser.add_argument("--dpi", type=int, default=300, help="Figure resolution (default: 300).")
    args = parser.parse_args()
    if not args.results_dir and not (args.fold_metrics and args.native_summary):
        parser.error("Provide --results-dir, or both --fold-metrics and --native-summary.")
    base = Path(args.results_dir) if args.results_dir else None
    args.fold_metrics = Path(args.fold_metrics or base / "fold_metrics.tsv")
    args.native_summary = Path(args.native_summary or base / "native_summary.tsv")
    return args


class Figures:
    """Holds the loaded tables plus the derived cancer partition, and draws the figures."""

    def __init__(self, fold_metrics, native_summary, outdir):
        self.fm = pd.read_csv(fold_metrics, sep="\t")
        self.mm = pd.read_csv(native_summary, sep="\t")
        self.out = Path(outdir)
        self.out.mkdir(parents=True, exist_ok=True)

        size = (self.fm.assign(N=self.fm.n_train + self.fm.n_test)
                .groupby("tissue").agg(N=("N", "max"), K=("n_classes", "max")))
        self.size_n = size.N.to_dict()
        self.size_k = size.K.to_dict()
        self.tissues = sorted(self.size_n)

        # The partition is empirical: cancers whose own methylation forest beats their own RNA
        # forest.  These are exactly the points below the diagonal in F01.
        pivot = self.mm.pivot(index="tissue", columns="method",
                              values="balanced_accuracy_mean")
        self.meth_win = sorted(pivot.index[pivot["meth"] > pivot["rna"]])
        self.meth_win_set = set(self.meth_win)
        print(f"[data] {len(self.tissues)} cancers; meth > RNA in {len(self.meth_win)}: "
              f"{', '.join(self.meth_win)}", flush=True)

    # ------------------------------------------------------------- accessors
    def cell(self, comb, space, fusion, mode="raw", control="real"):
        m = self.fm[(self.fm.combination == comb) & (self.fm.space == space)
                    & (self.fm.fusion == fusion) & (self.fm.probability_mode == mode)
                    & (self.fm.control == control)]
        return m.set_index(["tissue", "seed", "fold"])["balanced_accuracy"]

    def paired(self, hi, lo):
        """Per-cancer mean and SE of the paired difference (hi - lo) over the 15 evaluations."""
        d = (self.cell(*hi) - self.cell(*lo)).dropna()
        g = d.groupby("tissue")
        return (g.mean().reindex(self.tissues),
                (g.std(ddof=1) / np.sqrt(g.size())).reindex(self.tissues))

    def pooled(self, comb, space, fusion, mode="raw"):
        return self.cell(comb, space, fusion, mode).groupby("tissue").mean().reindex(self.tissues)

    def aux_total(self, mod, space):
        return self.paired((f"rna+{mod}", space, "stacked_lr"), RNA_STACK)

    def native_ba(self, method):
        s = self.mm[self.mm.method == method].set_index("tissue")["balanced_accuracy_mean"]
        return s.reindex(self.tissues)

    def in_meth_win(self, labels):
        return np.array([lab in self.meth_win_set for lab in labels])

    # --------------------------------------------------------------- drawing
    def save(self, fig, stem, data):
        fig.savefig(self.out / f"{stem}.png", bbox_inches="tight")
        plt.close(fig)
        data.to_csv(self.out / f"{stem}.csv", index=False)
        print(f"[fig ] {stem}.png  (+ .csv)", flush=True)

    def _grid_x(self, ax):
        ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

    def _grid_y(self, ax):
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

    def _set_legend(self, ax, loc, counts=True):
        win = f"{LBL_WIN} (n={len(self.meth_win)})" if counts else LBL_WIN
        rest = (f"{LBL_REST} (n={len(self.tissues) - len(self.meth_win)})" if counts
                else LBL_REST)
        ax.legend(handles=[Patch(color=BLUE, label=win), Patch(color=GRAY, label=rest)],
                  loc=loc, fontsize=8.5)

    def emphasis_hbar(self, stem, title, xlabel, mean, se, xlim=None):
        """Per-cancer horizontal bars, highlighted set blue / complement gray, sorted."""
        s = mean.dropna().sort_values()
        labels, vals = list(s.index), s.values
        drv = self.in_meth_win(labels)
        xerr = se.reindex(labels).values if se is not None else None

        fig, ax = plt.subplots(figsize=(7.2, 8.4))
        y = np.arange(len(labels))
        ax.barh(y, vals, color=np.where(drv, BLUE, GRAY), height=0.72, zorder=3, xerr=xerr,
                error_kw=dict(ecolor=MUTED, elinewidth=0.8, capsize=0, alpha=0.9))
        ax.axvline(0, color=BASELINE, linewidth=1.2, zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        for tick, d in zip(ax.get_yticklabels(), drv):
            tick.set_color(INK if d else INK2)
            tick.set_fontweight("bold" if d else "normal")
        ax.set_ylim(-0.8, len(labels) - 0.2)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", pad=10)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}"))
        ax.tick_params(axis="x", labelsize=8.5)
        for lab in ax.get_xticklabels():
            lab.set_fontfamily("monospace")
        span = (xlim[1] - xlim[0]) if xlim else float(vals.max() - vals.min())
        for yi, (v, d) in enumerate(zip(vals, drv)):
            if d:
                off = 0.006 * span * (1 if v >= 0 else -1)
                ax.text(v + off, yi, f"{v:+.3f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=7.6, color=INK)
        self._grid_x(ax)
        self._set_legend(ax, "lower right")
        self.save(fig, stem, pd.DataFrame({
            "cancer": labels, "value": vals,
            "se": xerr if xerr is not None else np.nan, "meth_gt_rna": drv,
        }))

    # ------------------------------------------------------- F04-F09
    def contributions(self):
        specs = [
            ("F04_contrib_meth_rotated", "Contribution of methylation (rotated)",
             "meth", "rotated"),
            ("F05_contrib_meth_unrotated", "Contribution of methylation (unrotated)",
             "meth", "unrotated"),
            ("F06_contrib_rppa_rotated", "Contribution of RPPA (rotated)",
             "rppa", "rotated"),
            ("F07_contrib_rppa_unrotated", "Contribution of RPPA (unrotated)",
             "rppa", "unrotated"),
            ("F08_contrib_both_rotated", "Contribution of RPPA + methylation (rotated)",
             "rppa+meth", "rotated"),
            ("F09_contrib_both_unrotated", "Contribution of RPPA + methylation (unrotated)",
             "rppa+meth", "unrotated"),
        ]
        for stem, title, mod, space in specs:
            if mod == "rppa+meth":
                mean, se = self.paired(("rna+rppa+meth", space, "stacked_lr"), RNA_STACK)
            else:
                mean, se = self.aux_total(mod, space)
            self.emphasis_hbar(stem, title, "ΔBA vs RNA-only stacker  (raw probabilities)",
                               mean, se, xlim=(-0.05, 0.075))

    # ------------------------------------------------------- F03
    def waterfall(self):
        vals = [
            self.pooled("rna", "reference", "single").mean(),
            self.pooled(*RNA_STACK).mean(),
            self.pooled("rna+meth", "unrotated", "stacked_lr").mean(),
            self.pooled("rna+meth", "rotated", "stacked_lr").mean(),
        ]
        stages = ["RNA RF\n(argmax)", "RNA-only\nstacker", "+ unrotated\nmeth", "+ rotated\nmeth"]
        steps = [vals[0], vals[1] - vals[0], vals[2] - vals[1], vals[3] - vals[2]]
        bottoms = [0, vals[0], vals[1], vals[2]]

        fig, ax = plt.subplots(figsize=(8.2, 5.6))
        for i, (b, s) in enumerate(zip(bottoms, steps)):
            color = GRAY if i == 0 else (BLUE if s >= 0 else RED)
            ax.bar(i, s, bottom=b, color=color, width=0.62, zorder=3)
            ax.text(i, max(b + s, b) + 0.004, f"{vals[i]:.3f}" if i == 0 else f"{s:+.3f}",
                    ha="center", va="bottom", fontsize=9.5,
                    color=INK if i == 0 else (GOOD if s >= 0 else RED))
            if i > 0:
                ax.plot([i - 1 + 0.31, i - 0.31], [b, b], color=MUTED, linewidth=0.8,
                        linestyle=(0, (3, 3)))
        ax.set_xticks(range(4))
        ax.set_xticklabels(stages, fontsize=9.5)
        lo = min(vals) - 0.03
        ax.set_ylim(lo, max(vals) + 0.015)
        ax.set_ylabel("Macro balanced accuracy")
        ax.set_title("Where the fusion gain comes from — recalibration ≫ auxiliary",
                     loc="left", pad=10)
        self._grid_y(ax)

        total = vals[3] - vals[0]
        share = 100 * (vals[1] - vals[0]) / total if abs(total) > 1e-9 else float("nan")
        ax.text(0.02, 0.97,
                f"~{share:.0f}% of the visible {vals[0]:.3f}→{vals[3]:.3f} jump is RNA re-reading\n"
                "its own probabilities (recalibration); rotated methylation adds the small rest.",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)
        self.save(fig, "F03_decomposition_waterfall", pd.DataFrame({
            "stage": ["RNA_RF", "RNA_stacker", "unrot_meth", "rot_meth"], "macro_BA": vals,
        }))

    # ------------------------------------------------------- F10
    def significance(self):
        mean, se = self.aux_total("meth", "rotated")
        df = pd.DataFrame({"cancer": mean.index, "aux": mean.values,
                           "se": se.reindex(mean.index).values})
        df["N"] = df.cancer.map(self.size_n)
        df = df.dropna().sort_values("aux")
        drv = self.in_meth_win(df.cancer)
        lo, hi = df.aux - 1.96 * df.se, df.aux + 1.96 * df.se
        sig = (lo > 0) | (hi < 0)
        y = np.arange(len(df))

        fig, ax = plt.subplots(figsize=(7.4, 8.6))
        ax.errorbar(df.aux, y, xerr=1.96 * df.se, fmt="none", ecolor=MUTED, elinewidth=1.0,
                    capsize=2, zorder=2)
        ax.scatter(df.aux, y, s=40, color=np.where(drv, BLUE, GRAY), edgecolor=SURFACE,
                   linewidth=1.0, zorder=4)
        ax.axvline(0, color=BASELINE, linewidth=1.2, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(df.cancer, fontsize=8.5)
        for tick, d in zip(ax.get_yticklabels(), drv):
            tick.set_color(INK if d else INK2)
            tick.set_fontweight("bold" if d else "normal")
        for yi, (s, d) in enumerate(zip(sig, drv)):
            if s and d:
                ax.text(hi.iloc[yi] + 0.003, yi, "✳", va="center", fontsize=10, color=GOOD)
        ax.set_ylim(-0.8, len(df) - 0.2)
        ax.set_xlabel("methylation aux_total (rotated) ± 95% CI")
        ax.set_title(f"Per-cancer significance — the {len(self.meth_win)} meth > RNA cancers "
                     "clear zero", loc="left", pad=10)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}"))
        self._grid_x(ax)
        ax.legend(handles=[Patch(color=BLUE, label=LBL_WIN), Patch(color=GRAY, label=LBL_REST),
                           Line2D([0], [0], marker="$✳$", color=GOOD, linestyle="none",
                                  label="CI excludes 0")],
                  loc="lower right")
        self.save(fig, "F10_significance_errorbars", df.assign(significant=sig.values))

    # ------------------------------------------------------- F02
    def sample_sizes(self):
        order = sorted(self.tissues, key=lambda t: self.size_n[t])
        drv = self.in_meth_win(order)
        counts = [self.size_n[t] for t in order]
        per_class = [self.size_n[t] / self.size_k[t] for t in order]

        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 7.4), sharex=True)
        x = np.arange(len(order))
        a1.bar(x, counts, color=np.where(drv, BLUE, GRAY), width=0.74, zorder=3)
        a1.set_ylabel("patients (N)")
        a1.set_title("Cohort sizes are very uneven — the meth > RNA set (highlighted) are all "
                     "large cohorts", loc="left", pad=8)
        a2.bar(x, per_class, color=np.where(drv, BLUE, GRAY), width=0.74, zorder=3)
        a2.set_ylabel("patients per class")
        a2.set_xticks(x)
        a2.set_xticklabels(order, rotation=90, fontsize=8)
        for tick, d in zip(a2.get_xticklabels(), drv):
            tick.set_color(INK if d else INK2)
            tick.set_fontweight("bold" if d else "normal")
        for ax in (a1, a2):
            self._grid_y(ax)
        self._set_legend(a1, "upper left", counts=False)
        self.save(fig, "F02_sample_sizes", pd.DataFrame({
            "cancer": order, "N": counts, "classes": [self.size_k[t] for t in order],
            "patients_per_class": per_class, "meth_gt_rna": drv,
        }))

    # ------------------------------------------------------- F01, F11
    def native_comparison(self):
        meth, rna = self.native_ba("meth"), self.native_ba("rna")

        # F01 -- who wins natively
        common = [t for t in self.tissues if not np.isnan(meth[t]) and not np.isnan(rna[t])]
        mx = np.array([meth[t] for t in common])
        ry = np.array([rna[t] for t in common])
        drv = self.in_meth_win(common)

        fig, ax = plt.subplots(figsize=(6.8, 6.4))
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        ax.scatter(mx[~drv], ry[~drv], s=46, marker="^", color=GRAY, edgecolor=SURFACE,
                   linewidth=0.9, zorder=3, label=LBL_REST)
        ax.scatter(mx[drv], ry[drv], s=62, marker="o", color=BLUE, edgecolor=SURFACE,
                   linewidth=0.9, zorder=4, label=LBL_WIN)
        offsets = {"KIRCKICH": (-56, 2), "TGCT": (5, -12)}  # de-collide the top-right pair
        annotate = self.meth_win_set | {"TGCT", "KIRCKICH", "SKCM", "PCPG", "THYM", "SARC", "BRCA"}
        for t, xi, yi in zip(common, mx, ry):
            if t in annotate:
                ax.annotate(t, (xi, yi), fontsize=7.4, color=INK2,
                            xytext=offsets.get(t, (4, 3)), textcoords="offset points")
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.2, 1.0)
        ax.set_xlabel("native RF_meth balanced accuracy")
        ax.set_ylabel("native RF_rna balanced accuracy")
        ax.set_title("Methylation complements RNA only where it beats it", loc="left", pad=10)
        ax.text(0.97, 0.04,
                "below the diagonal → methylation out-classifies RNA\n"
                f"({', '.join(self.meth_win)})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.3, color=INK2)
        ax.legend(loc="upper left")
        self._grid_x(ax)
        self._grid_y(ax)
        self.save(fig, "F01_native_meth_vs_rna", pd.DataFrame({
            "cancer": common, "meth_BA": mx, "rna_BA": ry,
            "meth_minus_rna": mx - ry, "meth_gt_rna": drv,
        }))

        # F11 -- does the native advantage predict the realised fusion gain?
        advantage = meth - rna
        aux, _ = self.aux_total("meth", "rotated")
        common = [t for t in self.tissues
                  if not np.isnan(advantage[t]) and not np.isnan(aux[t])]
        x = np.array([advantage[t] for t in common])
        yv = np.array([aux[t] for t in common])
        drv = self.in_meth_win(common)
        rho, p_value = stats.spearmanr(x, yv)

        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        ax.axhline(0, color=BASELINE, linewidth=1.0, zorder=1)
        ax.axvline(0, color=BASELINE, linewidth=1.0, zorder=1)
        ax.scatter(x[~drv], yv[~drv], s=46, marker="^", color=GRAY, edgecolor=SURFACE,
                   linewidth=0.9, zorder=3, label=LBL_REST)
        ax.scatter(x[drv], yv[drv], s=62, marker="o", color=BLUE, edgecolor=SURFACE,
                   linewidth=0.9, zorder=4, label=LBL_WIN)
        annotate = self.meth_win_set | {"PCPG", "KIRP", "ACC", "TGCT", "SKCM"}
        for t, xi, yi in zip(common, x, yv):
            if t in annotate:
                ax.annotate(t, (xi, yi), fontsize=7.4, color=INK2, xytext=(4, 3),
                            textcoords="offset points")
        ax.set_xlabel("native methylation advantage  (RF_meth − RF_rna)")
        ax.set_ylabel("rotation-transfer fusion gain  (aux_total)")
        ax.set_title("Where methylation beats RNA is where fusion helps", loc="left", pad=10)
        p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
        ax.text(0.97, 0.05, f"Spearman ρ = {rho:+.2f}, {p_text}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color=INK2)
        ax.legend(loc="upper left")
        self._grid_x(ax)
        self._grid_y(ax)
        self.save(fig, "F11_meth_advantage_vs_fusion", pd.DataFrame({
            "cancer": common, "meth_minus_rna": x, "aux_total_rotated": yv, "meth_gt_rna": drv,
        }))


def main():
    args = get_args()
    style(args.dpi)
    figures = Figures(args.fold_metrics, args.native_summary, args.outdir)
    # Rendered in reading order, so the console log matches the figure numbering.
    figures.native_comparison()      # F01 and F11
    figures.sample_sizes()           # F02
    figures.waterfall()              # F03
    figures.contributions()          # F04-F09
    figures.significance()           # F10
    print(f"\nDone: 11 figures in {figures.out}")


if __name__ == "__main__":
    main()

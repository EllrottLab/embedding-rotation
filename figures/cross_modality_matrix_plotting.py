import os
import re
import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.transforms import blended_transform_factory, offset_copy

sys.path.append(os.path.abspath(".."))
from common import outfile_arg, outfile_save, pad_canvas_for_legend  # outfile_arg re-exported for the figures

CMAP = colormaps["Blues"]
CELL_IN = 0.6
CBAR_W_IN = 0.15
CBAR_GAP_IN = 0.15
BA_LABEL = "Subtype Recognition (Mean BA)"
BA_RANGE = (0.29, 0.72)
MATCH_AXES_IN = 5 * CELL_IN
MATCH_MARGINS_IN = (0.86, 0.97, 0.16, 0.86)
AE_MODALITIES = ["rna", "meth", "rppa"]


def omics_labels(dim):
    """{MOD}-AE-{dim} names for the three VAE-isect modalities at the given shared dim."""
    return {m: f"{m.upper()}-AE-{dim}" for m in AE_MODALITIES}


def get_label_colors(labels):
    """Categorical color map for a set of labels, sorted so colors are stable across plots.

    Parameters
    ----------
    labels : array-like
        Label values, repeats allowed.

    Returns
    -------
    dict
        Label to RGB tuple.
    """
    uniq = sorted(pd.unique(labels))
    return dict(zip(uniq, sns.color_palette("husl", len(uniq))))


def save_scaled(fig, outfile, scale=1.0, **kwargs):
    """Save via common.outfile_save, then scale the SVG's declared width/height.

    The viewBox is left alone, so everything rescales uniformly at render time.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    outfile : str or None
        Output path; None skips the save.
    scale : float
        Multiplier for the declared width/height. 1.0 saves unchanged.
    **kwargs
        Passed through to common.outfile_save.
    """
    outfile_save(fig, outfile, **kwargs)
    if outfile is None or scale == 1.0:
        return

    if not outfile.endswith(".svg"):
        outfile += ".svg"
    with open(outfile) as handle:
        svg = handle.read()

    def rescale(match):
        attribute, value, unit = match.group(1), float(match.group(2)), match.group(3) or ""
        return f'{attribute}="{value * scale:.4f}{unit}"'

    svg = re.sub(r'(width|height)="([\d.]+)(pt)?"', rescale, svg, count=2)
    with open(outfile, "w") as handle:
        handle.write(svg)


def make_norm(*mats):
    vals = np.concatenate([m.to_numpy().ravel() for m in mats])
    return Normalize(vmin=np.nanmin(vals), vmax=np.nanmax(vals))


def shared_norm(*mats):
    data_norm = make_norm(*mats)
    lo, hi = data_norm.vmin, data_norm.vmax
    if lo < BA_RANGE[0] or hi > BA_RANGE[1]:
        raise ValueError(f"Values span {lo:.3f}-{hi:.3f}, outside the shared BA_RANGE {BA_RANGE}; widen BA_RANGE (and regenerate the dependent heatmaps).")
    return Normalize(vmin=BA_RANGE[0], vmax=BA_RANGE[1])


def draw_matrix(ax, mat, sd, norm, labels, show_xticklabels, xtick_rotation=90):
    n_rows, n_cols = mat.shape
    vals, sds = mat.to_numpy(), sd.to_numpy()
    fs = plt.rcParams["xtick.labelsize"]

    ax.pcolormesh(np.ma.masked_invalid(vals), cmap=CMAP, norm=norm, edgecolors="lightgrey", linewidth=0.5)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([labels[m] for m in mat.index])
    upright = xtick_rotation == 90
    ax.set_xticklabels([labels[m] for m in mat.columns] if show_xticklabels else [], rotation=xtick_rotation,
                       ha="center" if upright else "right", rotation_mode="default" if upright else "anchor")
    ax.tick_params(length=0)

    for i in range(n_rows):
        for j in range(n_cols):
            v = vals[i, j]
            if np.isnan(v):
                continue
            r, g, b, _ = CMAP(norm(v))
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
            ax.text(j + 0.5, i + 0.5, f"{v:.3f}\n±{sds[i, j]:.3f}", ha="center", va="center", fontsize=fs,
                    fontweight="bold" if mat.index[i] == mat.columns[j] else "normal",
                    color="white" if dark else "black")


def add_colorbar(fig, ax_top, ax_bottom, norm, label=BA_LABEL):
    fig_w, fig_h = fig.get_size_inches()
    top, bottom = ax_top.get_position(), ax_bottom.get_position()
    cax = fig.add_axes([top.x1 + CBAR_GAP_IN / fig_w, bottom.y0, CBAR_W_IN / fig_w, top.y1 - bottom.y0])
    sm = ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)

    vmin, vmax = norm.vmin, norm.vmax
    thresh = (vmax - vmin) * 0.035
    cbar.set_ticks([t for t in cbar.get_ticks() if vmin <= t <= vmax and abs(t - vmin) > thresh and abs(t - vmax) > thresh])
    cbar.ax.set_ylim(vmin, vmax)
    cbar.ax.axhline(vmin, color="black", linewidth=2)
    cbar.ax.axhline(vmax, color="black", linewidth=2)
    trans = blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
    offset_trans = offset_copy(trans, fig=fig, x=plt.rcParams["ytick.major.pad"], y=0, units="points")
    for val in (vmin, vmax):
        cbar.ax.text(1, val, f"{val:.2f}", transform=offset_trans, va="center", ha="left", fontsize=plt.rcParams["ytick.labelsize"])
    cbar.set_label(label)


def plot_heatmaps(panels, norm, labels, xlabel, outfile, gap_in=0.3, match_size=False, xtick_rotation=90, xlabel_pad=None, cbar_label=BA_LABEL):
    """panels: list of (mat, sd, ylabel), stacked top to bottom; only the last shows x tick labels and xlabel.
    match_size: fixed square axes (MATCH_AXES_IN on a side) and a fixed page with margins (left, right, top, bottom) so differently sized matrices line up side by side."""
    n_rows = sum(m.shape[0] for m, _, _ in panels)
    n_cols = panels[0][0].shape[1]
    if match_size:
        cell_w, cell_h = MATCH_AXES_IN / n_cols, MATCH_AXES_IN / n_rows
        margin_l, margin_r, margin_t, margin_b = MATCH_MARGINS_IN
    else:
        cell_w = cell_h = CELL_IN
        margin_l, margin_t, margin_b = 1.4, 0.4, 0.4
        margin_r = 1.4 + CBAR_GAP_IN + CBAR_W_IN
    axes_w = n_cols * cell_w
    heights = [m.shape[0] * cell_h for m, _, _ in panels]
    fig_w = margin_l + axes_w + margin_r
    fig_h = margin_t + sum(heights) + gap_in * (len(panels) - 1) + margin_b
    fig = plt.figure(figsize=(fig_w, fig_h))

    axes = []
    y_top = fig_h - margin_t
    for k, ((mat, sd, ylabel), h) in enumerate(zip(panels, heights)):
        ax = fig.add_axes([margin_l / fig_w, (y_top - h) / fig_h, axes_w / fig_w, h / fig_h])
        draw_matrix(ax, mat, sd, norm, labels, show_xticklabels=(k == len(panels) - 1), xtick_rotation=xtick_rotation)
        ax.set_ylabel(ylabel)
        axes.append(ax)
        y_top -= h + gap_in
    axes[-1].set_xlabel(xlabel, labelpad=xlabel_pad)

    add_colorbar(fig, axes[0], axes[-1], norm, cbar_label)
    outfile_save(fig, outfile, bbox_inches=None if match_size else "tight")
    return fig


def plot_heatmap_row(panels, norm, labels, outfile, gap_in=0.95, xtick_rotation=90):
    margin_l, margin_r, margin_t, margin_b = MATCH_MARGINS_IN
    n = len(panels)
    lefts = [margin_l + i * (MATCH_AXES_IN + gap_in) for i in range(n)]
    fig_w = lefts[-1] + MATCH_AXES_IN + margin_r
    fig_h = margin_t + MATCH_AXES_IN + margin_b
    fig = plt.figure(figsize=(fig_w, fig_h))

    axes = []
    for i, (mat, sd) in enumerate(panels):
        ax = fig.add_axes([lefts[i] / fig_w, margin_b / fig_h, MATCH_AXES_IN / fig_w, MATCH_AXES_IN / fig_h])
        draw_matrix(ax, mat, sd, norm, labels, show_xticklabels=True, xtick_rotation=xtick_rotation)
        ax.set_ylabel("Source")
        ax.set_xlabel("Target")
        axes.append(ax)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extra, running = [0.0] * n, 0.0
    for i in range(1, n):
        bbox_in = axes[i].get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        extra[i] = max(0.0, lefts[i] - bbox_in.x0 - gap_in + 0.05)
    for i in range(n):
        running += extra[i]
        lefts[i] += running

    if running > 0:
        fig_w = lefts[-1] + MATCH_AXES_IN + margin_r
        fig.set_size_inches(fig_w, fig_h)
        for i, ax in enumerate(axes):
            ax.set_position([lefts[i] / fig_w, margin_b / fig_h, MATCH_AXES_IN / fig_w, MATCH_AXES_IN / fig_h])
        fig.canvas.draw()

    add_colorbar(fig, axes[-1], axes[-1], norm)
    pad_canvas_for_legend(fig, fig_w, fig_h)
    outfile_save(fig, outfile, bbox_inches=None)
    return fig

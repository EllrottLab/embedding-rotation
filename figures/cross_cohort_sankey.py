#!/usr/bin/env python

from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score, recall_score
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import argparse
import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
from common import outfile_save, outfile_arg, get_plot_options
from cross_cohort_umap import TITLE_GAP_IN, BOTTOM_MARGIN_IN, TEXT_COLOR
import scripts.cross_cohort_transform as cross_cohort_transform

_resolved_font_path = fm.findfont(fm.FontProperties(family=plt.rcParams["font.sans-serif"])) # Not stnd
FONT_FAMILY = f"{fm.FontProperties(fname=_resolved_font_path).get_name()}, sans-serif"

def get_args():
    parser = argparse.ArgumentParser(description="Creates a Sankey of embedded prediction -> reconstructed prediction -> True BRCA subtype.")
    parser.add_argument("-a", "--anchors", type=int, default = 400, help = "Number of anchors to use for rotation.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, choices=["tcga_to_meta", "meta_to_tcga"], default="meta_to_tcga", help="Cross cohort transformation (tcga_to_meta or meta_to_tcga)")
    parser.add_argument("-o", "--outfile", type=outfile_arg, default = "./svgs/cross_cohort_sankey_{transformation}.svg", help = "Outpath to save figure to, {transformation} is filled in (None -> No Save).")
    parser.add_argument("--pancancer", action="store_true", help="Use pan-cancer TCGA model (TCGA-RNA-AE) instead of BRCA-only (TCGA-BRCA-RNA-AE, default).")
    parser.add_argument("--savestats", action="store_true", help="Save the prediction stats as TSV (flag).")
    return parser.parse_args()

def create_sankey(df, color_map, outfile=None, font_size=None, height=None, width=None,
                   label_order=None, node_alpha=0.5, stage_labels=None,
                   margin=None, pad=None, thickness=None):
    cols = df.columns.tolist()
    if "true" not in cols or len(cols) < 3:
        raise ValueError("To create Sankey, df must contain a 'true' column and have at least 3 columns.")
    true_idx = cols.index("true")
    if true_idx not in (0, len(cols) - 1):
        raise ValueError("'true' column must be first or last in df.")

    labels = label_order if label_order is not None else df["true"].unique().tolist()
    n = len(labels)
    stages = cols
    num_stages = len(stages)
    flow_alpha = node_alpha
    bar_alpha = 1
    node_colors = []
    node_line_colors = []

    for l in labels:
        h = color_map[l]
        r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
        node_colors.append(f'rgba({r},{g},{b},{bar_alpha})')
        node_line_colors.append('white')
    node_colors = node_colors * num_stages
    node_line_colors = node_line_colors * num_stages

    node_counts = []
    for k in range(num_stages):
        counts = df[stages[k]].value_counts().reindex(labels, fill_value=0)
        node_counts.extend([counts[l] for l in labels])

    display_labels = [""] * len(node_counts)
    cms = []
    for k in range(num_stages - 1):
        cms.append(confusion_matrix(df[stages[k]], df[stages[k+1]], labels=labels))

    sources, targets, values, link_true_labels = [], [], [], []
    for k, cm in enumerate(cms):
        for i in range(n):
            for j in range(n):
                if cm[i, j] > 0:
                    subset = df[(df[stages[k]] == labels[i]) & (df[stages[k+1]] == labels[j])]
                    true_counts = subset["true"].value_counts().reindex(labels, fill_value=0)
                    for t in labels:
                        if true_counts[t] > 0:
                            sources.append(k*n + i)
                            targets.append((k+1)*n + j)
                            values.append(true_counts[t])
                            link_true_labels.append(t)

    link_colors = []
    for t in link_true_labels:
        h = color_map[t]
        r, g, b = int(h[1:3],16), int(h[3:5],16), int(h[5:7],16)
        link_colors.append(f'rgba({r},{g},{b},{flow_alpha})')

    height = height if height is not None else 450
    width = width if width is not None else 700
    pad = pad if pad is not None else 20
    thickness = thickness if thickness is not None else 20
    margin = margin if margin is not None else dict(l=120, r=120, t=40, b=20)
    plot_h = height - margin['t'] - margin['b']

    node_y = []
    node_heights = []
    for k in range(num_stages):
        counts = df[stages[k]].value_counts().reindex(labels, fill_value=0)
        scale = (plot_h - pad*(n-1)) / counts.sum()
        top = 0.0
        for l in labels:
            node_h = counts[l] * scale
            node_y.append((top + node_h/2) / plot_h)
            node_heights.append(node_h)
            top += node_h + pad

    node_x = [0.001 + (k/(num_stages-1))*0.998 for k in range(num_stages) for _ in range(n)]

    sankey_kwargs = dict(
        arrangement='fixed',
        node=dict(label=display_labels, color=node_colors, pad=pad, thickness=thickness,x=node_x, y=node_y, line=dict(width=0)),
        link=dict(source=sources, target=targets, value=values, color=link_colors))
    
    if font_size is not None:
        sankey_kwargs['textfont'] = dict(size=font_size)

    fig = go.Figure(go.Sankey(**sankey_kwargs))
    fig.update_layout(width=width, height=height, margin=margin, showlegend=False,font=dict(family=FONT_FAMILY, color=TEXT_COLOR))

    plot_w = width - margin['l'] - margin['r']
    half_w_frac = (thickness/2) / plot_w
    for idx in range(len(node_y)):
        xc, yc = node_x[idx], 1 - node_y[idx]
        half_h_frac = (node_heights[idx]/2) / plot_h
        fig.add_shape(type="rect", 
                      xref="paper", 
                      yref="paper",
                      x0=xc-half_w_frac, 
                      x1=xc+half_w_frac, 
                      y0=yc-half_h_frac, 
                      y1=yc+half_h_frac,
                      line=dict(color=node_line_colors[idx], width=0.5), 
                      fillcolor='rgba(0,0,0,0)')

    PT_TO_PX = 96 / 72
    count_fs = plt.rcParams["xtick.labelsize"] * PT_TO_PX
    node_fs = plt.rcParams["axes.labelsize"] * PT_TO_PX
    title_fs = plt.rcParams["axes.titlesize"] * PT_TO_PX  # matches cross_cohort_umap's panel-title size
    label_gap_px = 10
    annotations = []

    for k in (0, num_stages - 1):
        x_paper = k / (num_stages - 1)
        xanchor, xshift = ("right", -label_gap_px) if k == 0 else ("left", label_gap_px)
        for i in range(n):
            idx = k*n + i
            y_paper = 1 - node_y[idx]
            if k == true_idx:
                text = f"<span style='font-size:{node_fs}px'>{labels[i]}</span><br><span style='font-size:{count_fs}px'>n={node_counts[idx]}</span>"
            else:
                text = f"<span style='font-size:{node_fs}px'>{labels[i]}</span>"
            annotations.append(dict(x=x_paper, y=y_paper, xref="paper", yref="paper", xanchor=xanchor,yanchor="middle", text=text, showarrow=False, xshift=xshift))

    for k in range(1, num_stages):
        if true_idx == 0:
            # true is the source stage: every link shows the arriving stage's recall vs true.
            recall = recall_score(df["true"], df[stages[k]], labels=labels, average=None)
        elif stages[k] == "true":
            # Final link into the true stage: show the preceding stage's recall vs true.
            recall = recall_score(df["true"], df[stages[k-1]], labels=labels, average=None)
        else:
            recall = recall_score(df[stages[k]], df[stages[k-1]], labels=labels, average=None)
        x_mid = (k - 0.5) / (num_stages - 1)
        for i in range(n):
            src_idx, dst_idx = (k-1)*n + i, k*n + i
            y_mid = 1 - (node_y[src_idx] + node_y[dst_idx]) / 2
            text = f"<span style='font-size:{count_fs}px'>{100*recall[i]:.0f}%</span>"
            annotations.append(dict(x=x_mid, 
                                    y=y_mid, 
                                    xref="paper", 
                                    yref="paper", 
                                    xanchor="center",
                                    yanchor="middle", 
                                    text=text, 
                                    showarrow=False))

    if stage_labels is not None:
        for k, text in enumerate(stage_labels):
            annotations.append(dict(x=k/(num_stages-1), 
                                    y=1, xref="paper", 
                                    yref="paper",
                                     xanchor="center", 
                                     yanchor="bottom",
                                     text=f"<span style='font-size:{title_fs}px'>{text}</span>",
                                     showarrow=False, yshift=label_gap_px / 2))
            
    fig.update_layout(annotations=annotations)

    outfile_save(fig, outfile, fontmatch=True) # plotly font matching
    return fig

SANKEY_CORE_PX = get_plot_options()["thirdwidth"] * 96

def create_figure(df, outfile=None, transformation: str = "meta_to_tcga", savestats: bool = False):
    color_map = {'LumA': '#5F8BFB', 'LumB': '#DC1274', 'Basal': '#E76617', 'Her2': '#F3A808'}
    label_order = ['LumA', 'LumB', 'Her2', 'Basal']

    margin = dict(l=60, r=60, t=round(TITLE_GAP_IN * 96), b=round(BOTTOM_MARGIN_IN * 96))
    pad = 16
    thickness = 10

    canvas_width = SANKEY_CORE_PX + margin["l"] + margin["r"]
    canvas_height = SANKEY_CORE_PX + margin["t"] + margin["b"]
    source_cohort = "TCGA" if transformation == "tcga_to_meta" else "Metabric"
    stage_labels = ["Aligned", "Decoded", f"{source_cohort}"]
    df = df[["nodecode", "decoded", "true"]]

    if savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        df.to_csv(f"../benchmarking_stats/cross_cohort_sankey_{transformation}_predictions.tsv", sep="\t", index=True)
        print(f"Saved ../benchmarking_stats/cross_cohort_sankey_{transformation}_predictions.tsv")

    return create_sankey(df,
                        color_map=color_map,
                        outfile=outfile,
                        width=canvas_width,
                        height=canvas_height,
                        margin=margin,
                        pad=pad,
                        thickness=thickness,
                        label_order=label_order,
                        stage_labels=stage_labels)

def main():
    args = get_args()
    data = cross_cohort_transform.load_cohort_data(dim=args.dim, models_dir=args.models_dir, brca=not args.pancancer)
    pred_df, _, _, _ = cross_cohort_transform.generate_predictions(
        direction=args.transformation, data=data, num_anchors=args.anchors)
    outfile = args.outfile.format(transformation=args.transformation) if args.outfile is not None else None
    create_figure(df=pred_df, outfile=outfile, transformation=args.transformation, savestats=args.savestats)

if __name__ == "__main__":
    main()
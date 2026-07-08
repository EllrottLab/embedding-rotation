#!/usr/bin/env python3

from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
import plotly.graph_objects as go
import argparse
import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
from common import outfile_save
import scripts.cross_cohort_prediction as cross_cohort_prediction


def get_args():
    parser = argparse.ArgumentParser(description="Creates a Sankey of True BRCA subtype to embedded prediction, to reconstructed prediction.")
    parser.add_argument("-a", "--anchors", type=int, default = 100, help = "Number of anchors to use for rotation.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, choices=["tcga>meta", "meta>tcga", "both"], default="meta>tcga", help="Cross cohort transformation (tcga>meta, meta>tcga, or both)")
    parser.add_argument("-o", "--outfile", default = "./fig33_transform_prediction_sankey.py", help = "Outpath to save figure to (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the prediction stats as TSV (flag).")
    return parser.parse_args()

def create_sankey(df, color_map, outfile=None, report:bool = False, font_size=None, height=None, width=None,
                   label_order=None, node_alpha=0.5, stage_labels=None):
    cols = df.columns.tolist()
    if cols[0] != "True" or len(cols) < 3:
        raise ValueError("To create Sankey, df must start with 'True' and have at least 3 columns.")

    labels = label_order if label_order is not None else df["True"].unique().tolist()
    n = len(labels)
    stages = cols
    num_stages = len(stages)
    flow_alpha = node_alpha
    bar_alpha = (flow_alpha * 1.25)
    edge_alpha = 1

    node_colors = []
    node_line_colors = []
    for l in labels:
        h = color_map[l]
        r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
        node_colors.append(f'rgba({r},{g},{b},{bar_alpha})')
        node_line_colors.append(f'rgba({r},{g},{b},{edge_alpha})')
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

    if report:
        print("####### REPORTS #######")
        for k in range(num_stages - 1):
            print(f"### {stages[k]} → {stages[k+1]} ###")
            print(f"Balanced Accuracy: {balanced_accuracy_score(df[stages[k]], df[stages[k+1]]):.4f}")
            print(classification_report(df[stages[k]], df[stages[k+1]], labels=labels))
        print(f"### {stages[0]} → {stages[-1]} ###")
        print(f"Balanced Accuracy: {balanced_accuracy_score(df[stages[0]], df[stages[-1]]):.4f}")
        print(classification_report(df[stages[0]], df[stages[-1]], labels=labels))

    sources, targets, values = [], [], []
    for k, cm in enumerate(cms):
        for i in range(n):
            for j in range(n):
                if cm[i, j] > 0:
                    sources.append(k*n + i)
                    targets.append((k+1)*n + j)
                    values.append(cm[i, j])

    link_colors = []
    for s in sources:
        h = color_map[labels[s % n]]
        r, g, b = int(h[1:3],16), int(h[3:5],16), int(h[5:7],16)
        link_colors.append(f'rgba({r},{g},{b},{flow_alpha})')

    height = height if height is not None else 450
    width = width if width is not None else 700
    pad, thickness = 20, 20
    margin = dict(l=120, r=120, t=40, b=20)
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
        node=dict(label=display_labels, color=node_colors, pad=pad, thickness=thickness,
                   x=node_x, y=node_y, line=dict(width=0)),
        link=dict(source=sources, target=targets, value=values, color=link_colors))
    if font_size is not None:
        sankey_kwargs['textfont'] = dict(size=font_size)

    fig = go.Figure(go.Sankey(**sankey_kwargs))
    fig.update_layout(width=width, height=height, margin=margin)

    # go.Sankey's node.line.color silently ignores per-node arrays (falls back to
    # black), so draw the per-category borders ourselves as overlaid rect shapes.
    plot_w = width - margin['l'] - margin['r']
    half_w_frac = (thickness/2) / plot_w
    for idx in range(len(node_y)):
        xc, yc = node_x[idx], 1 - node_y[idx]
        half_h_frac = (node_heights[idx]/2) / plot_h
        fig.add_shape(type="rect", xref="paper", yref="paper",
                      x0=xc-half_w_frac, x1=xc+half_w_frac, y0=yc-half_h_frac, y1=yc+half_h_frac,
                      line=dict(color=node_line_colors[idx], width=0.5), fillcolor='rgba(0,0,0,0)')

    annotations = []
    for k in range(num_stages):
        x_paper = k / (num_stages - 1)
        is_endpoint = k == 0 or k == num_stages - 1
        for i in range(n):
            idx = k*n + i
            y_paper = 1 - node_y[idx]
            if k == 0:
                xanchor, xshift = "right", -10
            elif k == num_stages - 1:
                xanchor, xshift = "left", 10
            else:
                xanchor, xshift = "left", 13
            if is_endpoint:
                text = f"{labels[i]}<br><span style='font-size:9px'>n={node_counts[idx]}</span>"
            else:
                text = f"<span style='font-size:9px'>n={node_counts[idx]}</span>"
            annotations.append(dict(x=x_paper, y=y_paper, xref="paper", yref="paper", xanchor=xanchor,
                                     yanchor="middle", text=text, showarrow=False, xshift=xshift))

    if stage_labels is not None:
        for k, text in enumerate(stage_labels):
            annotations.append(dict(x=k/(num_stages-1), y=1, xref="paper", yref="paper",
                                     xanchor="center", yanchor="bottom", text=text,
                                     showarrow=False, yshift=8))
    fig.update_layout(annotations=annotations)

    outfile_save(fig, outfile)

    return fig

COHORT_DISPLAY = {"tcga": "TCGA", "meta": "METABRIC"}

def create_figure_33(df, outfile=None, report:bool = False, transformation: str = "meta>tcga"):
    color_map = {'LumA': '#5F8BFB', 'LumB': '#DC1274', 'Basal': '#E76617', 'Her2': '#F3A808'}
    label_order = ['LumA', 'LumB', 'Her2', 'Basal']
    src_key, dst_key = transformation.split(">")
    src, dst = COHORT_DISPLAY.get(src_key, src_key), COHORT_DISPLAY.get(dst_key, dst_key)
    big, small = "font-size:13px", "font-size:10px"
    stage_labels = [
        f"<span style='{big}'><b>Source</b></span><br><span style='{small}'>{src}</span>",
        f"<span style='{big}'><b>Embedded</b></span><br><span style='{small}'>{src} → {dst} (No Decode)</span>",
        f"<span style='{big}'><b>Target</b></span><br><span style='{small}'>{src} → {dst}</span>"]
    return create_sankey(df, color_map=color_map, outfile=outfile, report=report, width=700,
                          label_order=label_order, stage_labels=stage_labels)

def main():
    args = get_args()
    data = cross_cohort_prediction.load_cohort_data(dim=args.dim, models_dir=args.models_dir)
    pred_df, _, _, _ = cross_cohort_prediction.generate_predictions(
        direction=args.transformation, data=data, num_anchors=args.anchors)
    create_figure_33(df=pred_df, outfile=args.outfile, transformation=args.transformation)

    if args.savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        pred_df.to_csv(f"../benchmarking_stats/fig33_{args.transformation.replace('>','_')}_predictions.tsv", sep="\t", index=True)

#!/usr/bin/env python3

from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
import plotly.graph_objects as go
import argparse
import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import notebooks.cross_cohort_prediction as cross_cohort_prediction
import torch
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory


def get_args():
    parser = argparse.ArgumentParser(description="Creates a Sankey of True BRCA subtype to embedded prediction, to reconstructed prediction.")
    parser.add_argument("-a", "--anchors", default = 100, help = "Number of anchors to use for rotation.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, choices=["tcga>meta", "meta>tcga", "both"], default="meta>tcga", help="Cross cohort transformation (tcga>meta, meta>tcga, or both)")
    parser.add_argument("-o", "--outfile", default = "./fig33_transform_prediction_sankey.py", help = "Outpath to save figure to (None -> No Save).")
    return parser.parse_args()

def create_sankey(df, color_map, outfile=None, report:bool = False, font_size=None, height=None):
    if df.columns.tolist() != ["True", "Embedded", "Decoded"]:
        raise ValueError("To create Sankey, df must have three columns: 'True', 'Embedded', 'Decoded'.")

    labels = df["True"].unique().tolist()
    n = len(labels)
    node_labels = labels + labels + labels
    node_colors = [color_map[l] for l in labels] * 3

    cm1 = confusion_matrix(df["True"],     df["Embedded"], labels=labels)
    cm2 = confusion_matrix(df["Embedded"], df["Decoded"],  labels=labels)

    if report:
        print("####### REPORTS #######")
        print("### True → Embedded ###")
        print(f"Balanced Accuracy: {balanced_accuracy_score(df['True'], df['Embedded']):.4f}")
        print(classification_report(df["True"], df["Embedded"], labels=labels))

        print("### Embedded → Decoded ###")
        print(f"Balanced Accuracy: {balanced_accuracy_score(df['Embedded'], df['Decoded']):.4f}")
        print(classification_report(df["Embedded"], df["Decoded"], labels=labels))

        print("### True → Decoded ###")
        print(f"Balanced Accuracy: {balanced_accuracy_score(df['True'], df['Decoded']):.4f}")
        print(classification_report(df["True"], df["Decoded"], labels=labels))

    sources, targets, values = [], [], []
    for i in range(n):
        for j in range(n):
            if cm1[i, j] > 0:
                sources.append(i)
                targets.append(n + j)
                values.append(cm1[i, j])
            if cm2[i, j] > 0:
                sources.append(n + i)
                targets.append(2*n + j)
                values.append(cm2[i, j])

    link_colors = []
    for s in sources:
        h = color_map[labels[s % n]]
        r, g, b = int(h[1:3],16), int(h[3:5],16), int(h[5:7],16)
        link_colors.append(f'rgba({r},{g},{b},0.4)')

    sankey_kwargs = dict(
        arrangement='snap',
        node=dict(label=node_labels, color=node_colors, pad=20, thickness=20),
        link=dict(source=sources, target=targets, value=values, color=link_colors))
    if font_size is not None:
        sankey_kwargs['textfont'] = dict(size=font_size)

    fig = go.Figure(go.Sankey(**sankey_kwargs))
    if height is not None:
        fig.update_layout(height=height)

    if outfile:
        fig.write_image(outfile, format="svg")
        print(f"Saved Sankey to {outfile}")

    return fig


def create_figure_33(df, outfile=None, report:bool = False):
    color_map = {'LumA': '#5F8BFB', 'LumB': '#DC1274', 'Basal': '#E76617', 'Her2': '#F3A808'}
    return create_sankey(df, color_map=color_map, outfile=outfile, report=report)

def main():
    args = get_args()
    data = cross_cohort_prediction.load_cohort_data(dim=args.dim, models_dir=args.models_dir)
    pred_df, _, _, _ = cross_cohort_prediction.generate_predictions(
        direction=args.transformation, data=data, num_anchors=args.anchors)
    create_figure_33(df=pred_df, outfile=args.outfile)
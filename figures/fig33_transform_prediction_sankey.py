#!/usr/bin/env python3

from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
import plotly.graph_objects as go
import argparse
import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
from notebooks.common import outfile_save
import notebooks.cross_cohort_prediction as cross_cohort_prediction


def get_args():
    parser = argparse.ArgumentParser(description="Creates a Sankey of True BRCA subtype to embedded prediction, to reconstructed prediction.")
    parser.add_argument("-a", "--anchors", type=int, default = 100, help = "Number of anchors to use for rotation.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model Size to Load (Default:512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models/data directory")
    parser.add_argument("-t", "--transformation", type=str, choices=["tcga>meta", "meta>tcga", "both"], default="meta>tcga", help="Cross cohort transformation (tcga>meta, meta>tcga, or both)")
    parser.add_argument("-o", "--outfile", default = "./fig33_transform_prediction_sankey.py", help = "Outpath to save figure to (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the prediction stats as TSV (flag).")
    return parser.parse_args()

def create_sankey(df, color_map, outfile=None, report:bool = False, font_size=None, height=None):
    cols = df.columns.tolist()
    if cols[0] != "True" or len(cols) < 3:
        raise ValueError("To create Sankey, df must start with 'True' and have at least 3 columns.")

    labels = df["True"].unique().tolist()
    n = len(labels)
    stages = cols
    num_stages = len(stages)
    node_labels = labels * num_stages
    node_colors = [color_map[l] for l in labels] * num_stages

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

    outfile_save(fig, outfile)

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

    if args.savestats:
        if not os.path.exists("../benchmarking_stats"):
            os.makedirs("../benchmarking_stats")
        pred_df.to_csv(f"../benchmarking_stats/fig33_{args.transformation.replace('>','_')}_predictions.tsv", sep="\t", index=True)

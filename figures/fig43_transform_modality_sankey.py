#!/usr/bin/env python3

import argparse
import sys
import os
import matplotlib.cm as cm
import matplotlib.colors as mcolors
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import scripts.cross_modality_prediction as cross_modality_prediction
from fig33_transform_prediction_sankey import create_sankey
# May require large VRAM allocation to load models. Request 40GB+ GPU if VRAM OOM occurs. (Tested with 10GB ,40GB)

def get_args():
    parser = argparse.ArgumentParser(description="Creates a Sankey of True cancer type to RNA-space prediction to decoded RPPA prediction.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors to use for rotation.")
    parser.add_argument("-d", "--dim", type=int, default=512, help="Model size to load (default: 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models directory.")
    parser.add_argument("-t", "--transformation", type=str, choices=["meth>rppa", "rppa>meth", "both"], default="both", help="Cross modality transformation direction (Default: both).")
    parser.add_argument("-o", "--outfile", type = str, default="./svgs/fig43_sankey_{t}.svg", help="Output path for figure with {t} for transformation notation (None -> No Save).")
    parser.add_argument("--savestats", action="store_true", help="Save the prediction stats as TSV (flag).")
    return parser.parse_args()

def make_color_map(labels):
    cancers = sorted(set(l.split("_")[0] for l in labels))
    palette = cm.get_cmap('nipy_spectral', len(cancers))
    cancer_colors = {c: mcolors.to_hex(palette(i)) for i, c in enumerate(cancers)}
    return {label: cancer_colors[label.split("_")[0]] for label in labels}

def main():
    args = get_args()
    transformation = args.transformation
    dim = args.dim
    num_anchors = args.anchors
    models_dir = args.models_dir
    outfile = args.outfile

    if transformation == "both":
        for trans in ["meth>rppa", "rppa>meth"]:
            t = trans.replace(">","_")
            pred_df, _, _, _ = cross_modality_prediction.generate_predictions(
                direction=trans,
                device=None,
                dtype=None,
                dim=dim,
                models_dir=models_dir,
                num_anchors =num_anchors)
            
            color_map = make_color_map(pred_df["True"].unique())
            create_sankey(df=pred_df, color_map=color_map, outfile=outfile.format(t=t), font_size=5, height=3000)

            if args.savestats:
                if not os.path.exists("../benchmarking_stats"):
                    os.makedirs("../benchmarking_stats")
                pred_df.to_csv(f"../benchmarking_stats/fig43_{t}_predictions.tsv", sep="\t", index=True)

    else:
        t = transformation.replace(">","_")
        pred_df, _, _, _ = cross_modality_prediction.generate_predictions(
            direction=transformation,
            device=None,
            dtype=None,
            dim=dim,
            models_dir=models_dir,
            num_anchors =num_anchors)

        color_map = make_color_map(pred_df["True"].unique())
        create_sankey(df=pred_df, color_map=color_map, outfile=outfile.format(t=t), font_size=5, height=3000)

        if args.savestats:
            if not os.path.exists("../benchmarking_stats"):
                os.makedirs("../benchmarking_stats")
            pred_df.to_csv(f"../benchmarking_stats/fig43_{t}_predictions.tsv", sep="\t", index=True)

if __name__ == "__main__":
    main()
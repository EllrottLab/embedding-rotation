#!/usr/bin/env python3

import numpy as np 
import sys 
import os
import pandas as pd
np.random.seed(123) # For reproducibility
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import notebooks.common as common
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale
import embkit.models.vae.vae
import torch
import argparse
import matplotlib.pyplot as plt
import umap

def get_args():
    parser = argparse.ArgumentParser(description="Creates a paneled plot with: UMAP of TCGA BRCA, UMAP of MetaBric, and UMAP of MetaBric after Rotation.")
    parser.add_argument("-d", "--dim", type = str, default = 512, help = "Dimension to use for the panel plot (default = 512).")
    parser.add_argument("-m", "--models_dir", type = str, default = "../models/allmodels", help = "Directory where the built models live (default = ../models/allmodels)")
    parser.add_argument("-c", "--count", default = None, help = "Number of Anchors to Use for Alignment (default = None -> All Genes).")
    parser.add_argument("-o", "--outfile", default = "./fig32_umap_alignment.svg", help = "Path to save the figure. (None -> No Save)")
    return parser.parse_args()

def create_figure32(dim:int, models_dir:str, count, outfile):

    '''Creates a 3-panel UMAP figure (TCGA, Metabric, Metabric Rotated to TCGA) as described in README.md 3.2.
        - outfile: Path to save figure (default: None -> No Save)
    '''
    
    dtype = torch.float32
    device = get_device()

    mbModel = factory.load(f"{models_dir}/metabric.rna_tumor.{dim}.model", device=device, dtype=dtype).eval()
    #tcgaModel = factory.load(f"{models_dir}/tcga.brca.rna_tumor.{dim}.model", device=device, dtype=dtype).eval() # TCGA BRCA Subset
    tcgaModel = factory.load(f"{models_dir}/tcga.rna_tumor.{dim}.model", device=device, dtype=dtype).eval() # Full Pancan TCGA

    tcgaDF = common.load_tcga_brca_rna()
    mbDF = common.load_metabric_rna()
    tcgaSubtypes = common.load_tcga_brca_subtypes()
    mbSubtypes = common.load_metabric_subtypes()

    with torch.no_grad():
        tcgaTensor = dataframe_tensor(tcgaDF, device=device, dtype=dtype)
        mbTensor = dataframe_tensor(mbDF, device=device, dtype=dtype)
        tcgaEncoded = tensor_dataframe(tcgaModel.encoder(tcgaTensor)[2], index=tcgaDF.index)
        mbEncoded = tensor_dataframe(mbModel.encoder(mbTensor)[2], index=mbDF.index)

    tcgaSamples = tcgaDF.index.intersection(tcgaSubtypes.index)
    mbSamples = mbEncoded.index.intersection(mbSubtypes.index)

    alignTCGA, alignMB, _ = matrix_spearman_alignment_linear(tcgaDF, mbDF)
    alignTCGA = pd.Index(alignTCGA)
    alignMB = pd.Index(alignMB)

    if count == None:
        count = len(alignMB)
    try:
        count = int(count)
    except (ValueError, TypeError):
        raise TypeError("Count (-c) must be an integer or None.")

    c = np.random.choice(len(alignMB), count, replace=False)
    R, k = procrustes_scale(mbEncoded.loc[alignMB[c]], tcgaEncoded.loc[alignTCGA[c]])
    mbRotate = (mbEncoded.dot(R)) * k # Rotate, No Decode for UMAP

    tcga_arr = np.array(tcgaEncoded.loc[tcgaSamples])
    scaler = StandardScaler().fit(tcga_arr)
    reducer = umap.UMAP(random_state=123, n_jobs=1).fit(scaler.transform(tcga_arr))
    tcga = reducer.transform(scaler.transform(tcga_arr))
    tcgaSubtypes = tcgaSubtypes[tcgaSamples]
    mb = reducer.transform(scaler.transform(np.array(mbEncoded.loc[mbSamples])))
    rotated_mb = reducer.transform(scaler.transform(np.array(mbRotate.loc[mbSamples])))
    mbSubtypes = mbSubtypes[mbSamples]
    
    subtypes_order = ['LumA', 'LumB', 'Basal', 'Her2']
    colorblind = {
        'LumA':  "#5F8BFB",
        'LumB':  "#DC1274",
        'Basal': "#E76617",
        'Her2':  "#F3A808"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    all_points = np.vstack([tcga, mb, rotated_mb])
    x_min, x_max = all_points[:, 0].min() - 1, all_points[:, 0].max() + 1
    y_min, y_max = all_points[:, 1].min() - 1 , all_points[:, 1].max() +1

    datasets = [
        (tcga, tcgaSubtypes, "TCGA"),
        (mb, mbSubtypes, "Metabric"),
        (rotated_mb, mbSubtypes, "Metabric Rotated to TCGA")]

    for ax, (coords, subtypes, title) in zip(axes, datasets):
        av = 1
        if title == "MB":
            av = 0.5
        for subtype in subtypes_order:
            mask = subtypes.values == subtype
            ax.scatter(coords[mask, 0], coords[mask, 1], label=subtype, s=3, alpha=av, color=colorblind[subtype])
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(title, fontsize=14)
        ax.tick_params(axis="y", labelsize=12)
        if title != "TCGA":
            ax.get_yaxis().set_visible(False)
        ax.tick_params(axis="x", labelsize=12)
        ax.legend(markerscale=3)

    fig.tight_layout()

    if outfile:
        dpi = 300
        fig.savefig(outfile, format="svg", bbox_inches="tight", dpi=dpi)
        print(f"Saved Figure 3.2 to {outfile}")

    return(fig)

def main():
    args = get_args()
    count = args.count
    dim = args.dim
    models_dir = args.models_dir
    outfile = args.outfile
    return create_figure32(dim = dim, count=count, models_dir = models_dir, outfile=outfile)



if __name__ == "__main__":
    main()
#!/usr/bin/env python
import json
import pandas as pd
import numpy as np
import common
import torch

from pathlib import Path

from glob import glob

from embkit import dataframe_tensor, tensor_dataframe, get_device
from embkit.models import VAE
from embkit import factory
from embkit.align import matrix_spearman_alignment_linear, procrustes, procrustes_scale
np.random.seed(123)

BASEDIR = Path(__file__).parent
torch.no_grad()
device = get_device()
dtype=torch.float32

def calc_rmsd(P, Q): # from tcga_rmsd.ipynb
    """
    Calculate the standard RMSD between two sets of coordinates P and Q.
    P and Q must be numpy arrays of the same shape (N, D).
    """
    diff = P - Q
    rmsd_value = np.sqrt(np.sum(diff**2) / P.shape[0])
    return rmsd_value

dims = [64, 128, 256, 512, 768, 1024, 1280] # USER SET DIMS HERE (Add to argparse later??)

mapping = {}
for i in glob(str(BASEDIR / "../models/genesplit/*.tsv")):
    p = Path(i)
    n = p.name.split(".")[0]
    mapping[n] = mapping.get(n, []) + [p]

for dim in dims:

    full_results = {}
    rmsd_results = {} #Fig2

    for name, pathbase in mapping.items():
        df1 = common.load_expminmax_df(pathbase[0])
        #df1 = common.load_tcga_brca_rna(pathbase[0]) # Using BRCA samples only
        df1 = df1.rename(index=lambda x:x[:12])
        df2 = common.load_expminmax_df(pathbase[1])
        #df2 = common.load_tcga_brca_rna(pathbase[1]) # Using BRCA samples only
        df2 = df2.rename(index=lambda x:x[:12])

        model1 = factory.load( (pathbase[0].parent / (pathbase[0].stem + f".{dim}.model")), device=device ).eval()
        model2 = factory.load( (pathbase[1].parent / (pathbase[1].stem + f".{dim}.model")), device=device ).eval()

        df1Tensor = dataframe_tensor(df1).to(device)
        df2Tensor = dataframe_tensor(df2).to(device)

        with torch.no_grad():
            df1Embeded = model1.encode( df1Tensor )
            df2Embeded = model2.encode( df2Tensor )

        alignCount = 100
        alignSet = np.random.choice( len(df1), alignCount)

        R, k = procrustes_scale( df1Embeded[alignSet].cpu().numpy(), df2Embeded[alignSet].cpu().numpy() )

        df1Rotated = torch.matmul( df1Embeded, torch.tensor(R).to(device) ) * torch.tensor(k).to(device)

        with torch.no_grad():
            df1Projected = model2.decoder(df1Rotated)

        df1ProjectDf = pd.DataFrame(df1Projected.cpu().numpy(), index=df1.index, columns=df2.columns)

        # Pan-cancer Subtypes
        tcgaTypes = common.load_tcga_types()
        isect = tcgaTypes.index.intersection(df1.index)
        tcgaTypes = tcgaTypes[isect]
        tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
        tissues = tissueMap.unique()

        """ # BRCA Subtypes
        tcgaBrcaSubtypes = common.load_tcga_brca_subtypes()  # New Subtypes
        isect = tcgaBrcaSubtypes.index.intersection(df1.index)
        tcgaBrcaSubtypes = tcgaBrcaSubtypes[isect]
        """

        rmsd_vals = [calc_rmsd(df2.iloc[i].values, df1ProjectDf.iloc[i].values)
                    for i in range(df2.shape[0])]
        rmsd_results[name] = pd.Series(rmsd_vals, index=df2.index)

        r = common.sample_train_transfer_common_pc(df2, tissueMap, isect, df1ProjectDf) # tissueMap
        results = {"tissue_type": r}


        full_results[name] = results

    with open(BASEDIR / f"../results/tcga_genesplit.{dim}.json", "wt") as handle:
        json.dump(full_results, handle)

    pd.DataFrame(rmsd_results).to_csv(BASEDIR / f"../results/tcga_genesplit_rmsd.{dim}.tsv", sep="\t")

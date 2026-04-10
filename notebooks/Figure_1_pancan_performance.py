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

BASEDIR = Path(__file__).parent

torch.no_grad()
device = get_device()
# device="cpu"
#dtype=torch.bfloat16
dtype=torch.float32

mapping = {}
for i in glob(str(BASEDIR / "../models/genesplit/*.tsv")):
    p = Path(i)
    n = p.name.split(".")[0]
    mapping[n] = mapping.get(n, []) + [p]


full_results = {}

for name, pathbase in mapping.items():
    df1 = common.load_expminmax_df(pathbase[0])
    df1 = df1.rename(index=lambda x:x[:12])

    df2 = common.load_expminmax_df(pathbase[1])
    df2 = df2.rename(index=lambda x:x[:12])

    model1 = factory.load( (pathbase[0].parent / (pathbase[0].stem + ".256.model")), device=device ).eval()
    model2 = factory.load( (pathbase[1].parent / (pathbase[1].stem + ".256.model")), device=device ).eval()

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

    tcgaTypes = common.load_tcga_types()
    isect = tcgaTypes.index.intersection(df1.index)
    tcgaTypes = tcgaTypes[isect]
    tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
    tissues = tissueMap.unique()

    results = {}
    for t in tissues:
        curSet = tissueMap[ tissueMap[ isect ] == t ].index
        r = common.sample_train_transfer_common(df2, tcgaTypes, curSet, df1ProjectDf)
        results[t] = r
    full_results[name] = results

with open(BASEDIR / "../results/tcga_genesplit.json", "wt") as handle:
    json.dump(full_results, handle)

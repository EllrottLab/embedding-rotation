#!/usr/bin/env python

import sys
import os
import json
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm

from embkit.files import H5Writer

probeFile = sys.argv[1]
fileJSON = sys.argv[2]
dataDir = sys.argv[3]
outFile = sys.argv[4]

GROUP_NAME = "hm450"

df = pd.read_csv(probeFile, sep="\t")

# determine all the chromosome that are covered
seqs = list( i for i in df["CpG_chrm"].unique() if isinstance(i,str) and i.startswith("chr") )

# get the list of all the probes
probes = []
for c in seqs:
    cprobes = df[ (df["CpG_chrm"] == c) & ( df["probeID"].str.startswith("cg") ) ]["probeID"].sort_values().to_list()
    probes.extend( cprobes )

# scan a datad data directory for files to be convered
fileList = glob(os.path.join(dataDir, "*.tsv"))

# load file name mappings (from gdc-scan.py)
file_data = []
with open(fileJSON) as handle:
    for line in handle:
        file_data.append(json.loads(line))

# create mapping of file names to aliquot submitter id (ie TCGA barcode)
file_table = {}
for i in file_data:
    if "platform" in i and i["platform"] == "Illumina Human Methylation 450":
        file_table[i['id']] = i['cases'][0]['samples'][0]['portions'][0]['analytes'][0]['aliquots'][0]['submitter_id'][:16]

def name_translate(n):
    n = os.path.basename(n).replace(".tsv", "")
    return file_table.get(n,n)

name_list = list( name_translate(i) for i in fileList)

h5f = H5Writer(outFile, GROUP_NAME, index=name_list, columns=probes)

for i, f in tqdm(enumerate(fileList), total=len(fileList)):
    d = pd.read_csv(f, sep="\t", index_col=0, header=None, names=["value"])
    h5f.set_irow(i, d["value"][probes])

h5f.close()
#!/usr/bin/env python

"""One-time build of the TCGA RNA/Meth/RPPA sample intersection ID list.

Run this whenever the underlying TCGA data files change; generate_embeddings.py's
-i/--intersect path reads the cached output instead of reloading all three
full modalities on every run.
"""

import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import pandas as pd
import common
from embkit.files import H5Reader

OUTPATH = "../data/tcga_isect_ids.txt"

def patient_ids(index):
    '''Truncates sample barcodes to patient IDs (12 chars), keeping the first sample per patient, as load_tcga_rna/load_tcga_meth do.'''
    index = pd.Index(index).map(lambda x: x[:12])
    return index[~index.duplicated(keep="first")]

def __main__():
    tcgaTypes = common.load_tcga_types()

    with open(common.BASEDIR + "data/tcga.tumor.hugo.tsv") as f:
        f.readline() # Header
        rna_index = patient_ids([line.split("\t", 1)[0] for line in f])
    meth_index = patient_ids(H5Reader(common.BASEDIR + "data/tcga_HM450.hdf5", "hm450").index)
    rppa_index = pd.read_csv(common.BASEDIR + "data/rppa.tsv", sep="\t", index_col=0, usecols=[0]).index.map(lambda x: x[:12])

    # Same as load_tcga_all()
    isect = tcgaTypes.index.intersection(rna_index)
    isect = tcgaTypes[isect].index.intersection(meth_index)
    isect = tcgaTypes[isect].index.intersection(rppa_index)

    with open(OUTPATH, "w") as f:
        f.write("\n".join(isect))
    print(f"Saved {len(isect)} intersection sample IDs to {OUTPATH}")

if __name__ == "__main__":
    __main__()

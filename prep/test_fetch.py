#!/usr/bin/env python

import functools
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")) # Repo root (common.py), independent of the working directory
import pandas as pd
import common
from embkit.files import H5Reader

@functools.cache # Keep In Mem
def read_tsv_index(path):
    '''Row labels (first column) of a TSV, without parsing the matrix values.'''
    with open(path) as f:
        f.readline()
        return pd.Index([line.split("\t", 1)[0] for line in f])

@functools.cache
def read_tsv_header(path):
    '''Column labels of a TSV, without parsing the matrix values. Raw header symbols: read_csv would rename repeated symbols (Ex: ARID1B -> ARID1B.1)'''
    with open(path) as f:
        return pd.Index(f.readline().rstrip("\n").split("\t")[1:])

def load_tcga_rna_index():
    '''TCGA RNA sample barcodes, truncated to patient IDs (12 chars) and deduplicated.'''
    tcga_rna_index = read_tsv_index(common.BASEDIR + "data/tcga.tumor.hugo.tsv").map(lambda x: x[:12])
    return tcga_rna_index[~tcga_rna_index.duplicated(keep="first")]

def test_tcga_rna():
    tcga_rna_index = load_tcga_rna_index()
    tcga_rna_genes = read_tsv_header(common.BASEDIR + "data/tcga.tumor.hugo.tsv")

    tcga_types = common.load_tcga_types()
    isect = tcga_rna_index.intersection(tcga_types.index)
    tcga_tissue = tcga_types[isect].map(lambda x: x.split("_")[0])

    assert len(tcga_rna_index) == 9844, "Unexpected TCGA PanCancer RNA Size: Incorrect Number of Samples. Expected 9844."
    assert len(tcga_rna_genes) == 19077, "Unexpected TCGA PanCancer RNA Size: Incorrect Number of Genes. Expected 19077."
    assert len(isect) == 8233, "Unexpected TCGA PanCancer RNA Size: Incorrect Number of Labeled Samples. Expected 8233."
    assert tcga_tissue.nunique() == 26, "Unexpected TCGA PanCancer RNA Size: Incorrect Number of Cancer/Tumor Types. Expected 26."

def test_meta_rna():
    metabric_rna_index = read_tsv_index(common.BASEDIR + "data/metabric.hugo.tsv")
    metabric_header_genes = read_tsv_header(common.BASEDIR + "data/metabric.hugo.tsv")

    metabric_subtypes = common.load_metabric_subtypes()
    metabric_subtypes = metabric_subtypes[metabric_subtypes.index.intersection(metabric_rna_index)]

    assert len(metabric_rna_index) == 1964, "Unexpected Metabric RNA Size: Incorrect Number of Samples. Expected 1964."
    assert len(metabric_header_genes) == 20603, "Unexpected Metabric RNA Size: Incorrect Number of Genes (Probe Features). Expected 20603."
    assert metabric_header_genes.nunique() == 20385,  "Unexpected Metabric RNA Size: Incorrect Number of Gene Symbols. Expected 20385."
    assert metabric_header_genes[metabric_header_genes.duplicated()].nunique() == 199,  "Unexpected Metabric RNA Size: Incorrect Number Symbols Measured by >1 Probe. Expected 199."
    assert len(metabric_subtypes) == 1597,  "Unexpected Metabric RNA Size: Incorrect Number of Samples with a Pam50 Sig. Shared with TCGA. Expected 1597."
    assert metabric_subtypes.nunique() == 4,  "Unexpected Metabric RNA Size: Incorrect Number of Pam50 Subtypes. Expected 4."

def test_tcga_meta():
    tcga_rna_genes = read_tsv_header(common.BASEDIR + "data/tcga.tumor.hugo.tsv")
    metabric_header_genes = read_tsv_header(common.BASEDIR + "data/metabric.hugo.tsv")

    assert len(tcga_rna_genes.intersection(metabric_header_genes)) == 17895, "Unexpected Cross Cohort Overlap: Incorrect Number of Shared Genes. Expected 17895."

def test_tcgabrca_rna():
    tcga_rna_index = load_tcga_rna_index()
    tcga_rna_genes = read_tsv_header(common.BASEDIR + "data/tcga.tumor.hugo.tsv")

    tcga_types = common.load_tcga_types()

    tcga_brca_index = tcga_types[tcga_types.str.startswith("BRCA")].index.intersection(tcga_rna_index)
    tcga_brca_subtypes = common.load_tcga_brca_subtypes()
    tcga_brca_file_index = read_tsv_index(common.BASEDIR + "data/tcga.tumor.hugo.brca.tsv")
    tcga_brca_file_genes = read_tsv_header(common.BASEDIR + "data/tcga.tumor.hugo.brca.tsv")

    assert len(tcga_brca_index) == 995, "Unexpected TCGA BRCA RNA Size: Incorrect Number of Samples. Expected 995."
    assert len(tcga_rna_genes) == 19077, "Unexpected TCGA BRCA RNA Size: Incorrect Number of Genes. Expected 19077."
    assert tcga_brca_subtypes.nunique() == 4, "Unexpected TCGA BRCA RNA Size: Incorrect Number of Pam50 Subtypes. Expected 4."
    assert len(tcga_brca_file_index) == 995, "Unexpected TCGA BRCA RNA File Size: Incorrect Number of Samples. Expected 995."
    assert len(tcga_brca_file_genes) == 19077, "Unexpected TCGA BRCA RNA File Size: Incorrect Number of Genes. Expected 19077."

def test_tcga_rppameth():
    tcga_rna_index = load_tcga_rna_index()
    tcga_types = common.load_tcga_types()

    tcga_rppa_raw = pd.read_csv(common.BASEDIR + "data/rppa.tsv", sep="\t", index_col=0)
    rppa_all_primary = tcga_rppa_raw.index.str.match(r"^TCGA-..-....-01").all()
    tcga_rppa_raw = tcga_rppa_raw.rename(index=lambda x: x[:12])
    rppa_isect = tcga_rppa_raw.index.intersection(tcga_types.index)
    rppa_tissue = tcga_types[rppa_isect].map(lambda x: x.split("_")[0])

    meth_h5 = H5Reader(common.BASEDIR + "data/tcga_HM450.hdf5", "hm450")
    meth_index = pd.Index(meth_h5.index).map(lambda x: x[:12])
    meth_index = meth_index[~meth_index.duplicated(keep="first")]
    meth_isect = meth_index.intersection(tcga_types.index)
    meth_tissue = tcga_types[meth_isect].map(lambda x: x.split("_")[0])

    cm_isect = tcga_types.index.intersection(tcga_rna_index).intersection(meth_index).intersection(tcga_rppa_raw.index)
    cm_tissue_map = tcga_types[cm_isect].map(lambda x: x.split("_")[0])

    rna_rppa_isect = tcga_types.index.intersection(tcga_rna_index).intersection(tcga_rppa_raw.index)
    rna_rppa_tissue = tcga_types[rna_rppa_isect].map(lambda x: x.split("_")[0])
    raw_rna_rppa_isect = tcga_rna_index.intersection(tcga_rppa_raw.index)

    assert tcga_rppa_raw.shape[0] == 7559, "Unexpected TCGA RPPA Size: Incorrect Number of Samples. Expected 7559."
    assert tcga_rppa_raw.shape[1] == 487, "Unexpected TCGA RPPA Size: Incorrect Number of Features. Expected 487."
    assert rppa_tissue.nunique() == 26, "Unexpected TCGA RPPA Size: Incorrect Number of Cancer/Tumor Types. Expected 26."
    assert rppa_all_primary, "Unexpected TCGA RPPA Samples: Non-Primary-Tumor Barcodes Found. Expected TCGA -01 Barcodes Only."

    assert len(meth_index) == 8361, "Unexpected TCGA Meth Size: Incorrect Number of Samples. Expected 8361."
    assert meth_h5.shape[1] == 482391, "Unexpected TCGA Meth Size: Incorrect Number of Features. Expected 482391."
    assert meth_tissue.nunique() == 25, "Unexpected TCGA Meth Size: Incorrect Number of Cancer/Tumor Types. Expected 25."
    assert pd.Index(meth_h5.index).str.match(r"^TCGA-..-....-01").all(), "Unexpected TCGA Meth Samples: Non-Primary-Tumor Barcodes Found. Expected TCGA -01 Barcodes Only."

    assert len(cm_isect) == 5211, "Unexpected TCGA RNA/Meth/RPPA Overlap Set Size: Incorrect Number of Samples. Expected 5211."
    assert cm_tissue_map.nunique() == 25, "Unexpected TCGA RNA/Meth/RPPA Overlap Set Size:  Incorrect Number of Cancer/Tumor Types. Expected 25."

    assert len(raw_rna_rppa_isect) == 7205, "Unexpected TCGA RNA/RPPA Overlap Set Size: Incorrect Number of Samples (Any Label Status). Expected 7205."
    assert len(rna_rppa_isect) == 6142, "Unexpected TCGA RNA/RPPA Overlap Set Size: Incorrect Number of Samples (Labeled). Expected 6142."
    assert rna_rppa_tissue.nunique() == 26,  "Unexpected TCGA RNA/RPPA Overlap Set Size: Incorrect Number of Cancer/Tumor Types. Expected 26."

if __name__ == "__main__":
    test_tcga_rna()
    test_meta_rna()
    test_tcga_meta()
    test_tcgabrca_rna()
    test_tcga_rppameth()
    print("All Tests Passed: Fetched data have the expected samples, features, and labels.")

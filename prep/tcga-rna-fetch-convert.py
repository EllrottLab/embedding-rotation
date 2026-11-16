#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import gripql
import os
from tqdm import tqdm
from urllib.request import urlretrieve

basedir = os.path.dirname( os.path.abspath(__file__) )

host = "https://bmeg.io/grip"
creds = os.path.join(basedir, '../bmeg_credentials.json')
#host = "https://bmegio.ohsu.edu/grip"
#creds = os.path.join(basedir, "../bmegio.ohsu_credentials.json")
conn = gripql.Connection(url=host, credential_file=creds)

G = conn.graph("rc6_1")

projects = G.V('Program:TCGA').out("projects").render("$._id").execute()

if not os.path.exists(os.path.join(basedir, "../data/hgnc_complete_set.txt")):
    print("Downloading HGNC complete set...")
    urlretrieve("https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt", os.path.join(basedir, "../data/hgnc_complete_set.txt"))

dfs = {}

for p in tqdm(projects, position=0):
    q = G.V(p).out("cases").out("samples").as_("sample")
    q = q.has(gripql.eq("$.gdc_attributes.sample_type", "Primary Tumor"))
    q = q.out("aliquots").out("gene_expressions")
    q = q.render(["$sample.submitter_id", "$.values"])

    data = {}
    for row in tqdm(q, desc=f"Downloading tumor samples for {p}", position=1):
        data[row[0]] = row[1]
    dfs[p] = pd.DataFrame(data).transpose()

mergeDF = pd.concat( dfs.values() )

mergeDF = mergeDF[ ~mergeDF.index.map(lambda x:x[:12] ).duplicated(keep="first") ]

mergeDF.round(5).to_csv(os.path.join(basedir, "../data/tcga.tumor.ensembl.tsv"), sep="\t")

hgnc = pd.read_csv(os.path.join(basedir, "../data/hgnc_complete_set.txt"), sep="\t")

hgnc_ensembl = hgnc[ hgnc["locus_group"] == "protein-coding gene" ][["symbol", "ensembl_gene_id"]]

ensembl2hugo = pd.Series( hgnc_ensembl["symbol"].values, index=hgnc_ensembl["ensembl_gene_id"] ).to_dict()

hugoDF = mergeDF.rename(columns=ensembl2hugo)
hugoDF = hugoDF.drop(columns=hugoDF.columns[ hugoDF.columns.map( lambda x: x.startswith("ENSG") ) ])

hugoDF.round(5).to_csv(os.path.join(basedir, "../data/tcga.tumor.hugo.tsv"), sep="\t")

try:
    tcgaTypes = pd.read_csv(os.path.join(basedir, "../data/gdan_labels.tsv"), sep="\t", index_col=0, header=None, names=["type"])["type"]
    brcaPatients = tcgaTypes[ tcgaTypes.str.startswith("BRCA") ].index
    brcaDF = hugoDF[ hugoDF.index.map(lambda x: x[:12]).isin(brcaPatients) ]
    brcaDF.round(5).to_csv(os.path.join(basedir, "../data/tcga.tumor.hugo.brca.tsv"), sep="\t")
except FileNotFoundError:
    print("data/gdan_labels.tsv not available, did you complete the GDC download? Skipping tcga.tumor.hugo.brca.tsv...")

q = G.V(projects[0]).out("cases").out("samples").as_("sample")
#q = q.has(gripql.eq("$.gdc_attributes.sample_type", "Primary Tumor"))
q = q.distinct("$.gdc_attributes.sample_type")
q.execute()

normdfs = {}

for p in tqdm(projects, position=0):
    q = G.V(p).out("cases").out("samples").as_("sample")
    q = q.has(gripql.eq("$.gdc_attributes.sample_type", "Solid Tissue Normal"))
    q = q.out("aliquots").out("gene_expressions")
    q = q.render(["$sample.submitter_id", "$.values"])

    data = {}
    for row in tqdm(q, desc=f"Downloading normal samples for {p}", position=1):
        data[row[0]] = row[1]
    normdfs[p] = pd.DataFrame(data).transpose()

normMergeDF = pd.concat( normdfs.values() )
normHugoDF = normMergeDF.rename(columns=ensembl2hugo)

normHugoDF.to_csv(os.path.join(basedir, "../data/tcga.normal.hugo.tsv"), sep="\t")




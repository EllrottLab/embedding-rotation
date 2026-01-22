
"""
Helper functions that are used by multiple notebooks
"""

import os
import pandas as pd
from embkit.preprocessing import ExpMinMaxScaler, MinMaxScaler

BASEDIR = os.path.dirname( __file__ ) + "/"

def load_tcga_brca_rna():

    tcgaTypes = pd.read_csv(BASEDIR + "../data/gdan_labels.tsv", 
                            sep="\t", index_col=0, 
                            header=None, names=["type"])["type"]

    tcgaBrca = tcgaTypes[ tcgaTypes.str.startswith("BRCA") ].index
    
    tcgaDF = pd.read_csv(BASEDIR + "../data/tcga.tumor.hugo.tsv", sep="\t", index_col=0)
    tcgaDF = tcgaDF.rename(index=lambda x:x[:12])
    tcgaDF = tcgaDF.loc[ ~tcgaDF.index.duplicated(keep="first") ]

    tcgaBrcaDF = tcgaDF.loc[tcgaBrca]
    norm = ExpMinMaxScaler()
    norm.fit(tcgaBrcaDF)
    tcgaBrcaNormDF = pd.DataFrame( norm.transform(tcgaBrcaDF), index=tcgaBrcaDF.index, columns=tcgaBrcaDF.columns)
    return tcgaBrcaNormDF

def load_tcga_rna():
    tcgaDF = pd.read_csv(BASEDIR + "../data/tcga.tumor.hugo.tsv", sep="\t", index_col=0)
    tcgaDF = tcgaDF.rename(index=lambda x:x[:12])
    tcgaDF = tcgaDF.loc[ ~tcgaDF.index.duplicated(keep="first") ]

    norm = ExpMinMaxScaler()
    norm.fit(tcgaDF)
    tcgaNormDF = pd.DataFrame( norm.transform(tcgaDF), index=tcgaDF.index, columns=tcgaDF.columns)
    return tcgaNormDF

def load_tcga_types():
    tcgaTypes = pd.read_csv(BASEDIR + "../data/gdan_labels.tsv", 
                            sep="\t", index_col=0, 
                            header=None, names=["type"])["type"]
    return tcgaTypes    

def load_metabric_rna():
    metabricDF = pd.read_csv(BASEDIR+ "../data/metabric.hugo.tsv", sep="\t", index_col=0)
    norm = MinMaxScaler()
    norm.fit(metabricDF)
    metabricNormDF = pd.DataFrame( norm.transform(metabricDF), index=metabricDF.index, columns=metabricDF.columns )
    return metabricNormDF

def load_metabric_subtypes():
    mbClinical = pd.read_csv(BASEDIR + "../data/brca_metabric/data_clinical_patient.txt", sep="\t", index_col=0)[5:]
    mbSubtypes = mbClinical["Pam50 + Claudin-low subtype"].dropna()
    # remove subtypes not in TCGA
    mbSubtypes = mbSubtypes[ ~mbSubtypes.isin([ "claudin-low", "Normal" ])]
    return mbSubtypes

def load_tcga_brca_subtypes():
    tcgaBrcaTypes = {
        "BRCA_1":"LumA",
        "BRCA_2":"LumB",
        "BRCA_3":"Basal",
        "BRCA_4":"Her2",
        #"BRCA_5":"Normal"
    }
    tcgaTypes = pd.read_csv(BASEDIR + "../data/gdan_labels.tsv", 
                            sep="\t", index_col=0, header=None, 
                            names=["type"])["type"]
    tcgaBrca = tcgaTypes[ tcgaTypes.str.startswith("BRCA") ].index
    return tcgaTypes[tcgaBrca].map(lambda x: tcgaBrcaTypes[x])

def sample_train(X, y, samples):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(kf.split(X.loc[samples], y[samples] ))

    scores = []
    for train, test in folds:
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier()
        cls.fit(mb_X, mb_y)
    
        preds = cls.predict( X.loc[samples[test]] )
        labels = y[samples[test]]
        #s = balanced_accuracy_score(labels, preds)
        s = f1_score(labels, preds, average="weighted")
        scores.append(s)
    return scores
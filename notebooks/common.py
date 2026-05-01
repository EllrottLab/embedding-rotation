
"""
Helper functions that are used by multiple notebooks
"""

import os
import pandas as pd
import numpy as np

from tqdm import tqdm

from embkit.preprocessing import ExpMinMaxScaler, MinMaxScaler

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
import json 

BASEDIR = os.path.dirname( __file__ ) + "/"


def load_expminmax_df(path):
    df = pd.read_csv(path, sep="\t", index_col=0)
    norm = ExpMinMaxScaler()
    norm.fit(df)
    normDF = pd.DataFrame( norm.transform(df), index=df.index, columns=df.columns )
    return normDF

def load_tcga_brca_rna(path="../data/tcga.tumor.hugo.tsv"):
    # Added the option to specify the path
    tcgaTypes = pd.read_csv(BASEDIR + "../data/gdan_labels.tsv", 
                            sep="\t", index_col=0, 
                            header=None, names=["type"])["type"]

    tcgaBrca = tcgaTypes[ tcgaTypes.str.startswith("BRCA") ].index
    
    tcgaDF = pd.read_csv(BASEDIR + path, sep="\t", index_col=0)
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

def sample_train_transfer(X, y, samples, X_transfer, y_transfer, samples_transfer):
    """
    Train a classifier on the given samples and evaluate on the test fold and the transfer set.
    """
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(kf.split(X.loc[samples], y[samples] ))

    scores = []
    for train, test in tqdm(folds):
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier()
        cls.fit( mb_X, mb_y )
    
        preds = cls.predict( X.loc[samples[test]] )
        test_labels = y[samples[test]]
        s_test_balanced = balanced_accuracy_score(test_labels, preds)
        s_test_f1 = f1_score(test_labels, preds, average="weighted")
        train_labels = y[samples[train]]
        s_train_balanced = balanced_accuracy_score(train_labels, cls.predict(mb_X))
        s_train_f1 = f1_score(train_labels, cls.predict(mb_X), average="weighted")
        s_full_balanced = balanced_accuracy_score(y[samples], cls.predict(X.loc[samples]))
        s_full_f1 = f1_score(y[samples], cls.predict(X.loc[samples]), average="weighted")

        preds_transfer = cls.predict( X_transfer.loc[samples_transfer] )
        labels_transfer = y_transfer[samples_transfer]
        s_transfer_balanced = balanced_accuracy_score(labels_transfer, preds_transfer)
        s_transfer_f1 = f1_score(labels_transfer, preds_transfer, average="weighted")
        scores.append({
            "test_balanced": s_test_balanced, "test_f1": s_test_f1, 
            "train_balanced": s_train_balanced, "train_f1": s_train_f1, 
            "full_balanced": s_full_balanced, "full_f1": s_full_f1, 
            "transfer_balanced": s_transfer_balanced, "transfer_f1": s_transfer_f1
        })
    return scores

def sample_train_transfer_common(X, y, samples, X_transfer):
    """
    Train a classifier on the given samples and evaluate on the test fold and the transfer set.
    Samples common to both sets are in samples parameter. X_transfer is the inputs from a transferd view of the dataset
    """

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(kf.split(X.loc[samples], y[samples] ))

    scores = []
    for train, test in tqdm(folds):
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier()
        cls.fit( mb_X, mb_y )
    
        preds = cls.predict( X.loc[samples[test]] )
        test_labels = y[samples[test]]
        train_labels = y[samples[train]]

        s_test_balanced = balanced_accuracy_score(test_labels, preds)
        s_test_f1 = f1_score(test_labels, preds, average="weighted")

        s_train_balanced = balanced_accuracy_score(train_labels, cls.predict(mb_X))
        s_train_f1 = f1_score(train_labels, cls.predict(mb_X), average="weighted")

        s_full_balanced = balanced_accuracy_score(y[samples], cls.predict(X.loc[samples]))
        s_full_f1 = f1_score(y[samples], cls.predict(X.loc[samples]), average="weighted")

        preds_test_transfer = cls.predict( X_transfer.loc[samples[test]] )
        labels_test_transfer = y[samples[test]]

        preds_train_transfer = cls.predict( X_transfer.loc[samples[train]] )
        labels_train_transfer = y[samples[train]]
        
        s_transfer_test_balanced = balanced_accuracy_score(labels_test_transfer, preds_test_transfer)
        s_transfer_test_f1 = f1_score(labels_test_transfer, preds_test_transfer, average="weighted")
        s_transfer_train_balanced = balanced_accuracy_score(labels_train_transfer, preds_train_transfer)
        s_transfer_train_f1 = f1_score(labels_train_transfer, preds_train_transfer, average="weighted")

        scores.append({
            "test_balanced": s_test_balanced, "test_f1": s_test_f1, 
            "train_balanced": s_train_balanced, "train_f1": s_train_f1, 
            "full_balanced": s_full_balanced, "full_f1": s_full_f1, 
            "transfer_test_balanced": s_transfer_test_balanced, "transfer_test_f1": s_transfer_test_f1,
            "transfer_train_balanced": s_transfer_train_balanced, "transfer_train_f1": s_transfer_train_f1
        })
    return scores

def sample_train_transfer_common_pc(X, y, samples, X_transfer):
    """
    Same as sample_train_transfer_common but also calculates one vs rest ba, f1, and recall per class for the transfer test and train sets.
    """

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(kf.split(X.loc[samples], y[samples] ))

    scores = []
    for train, test in tqdm(folds):
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier()
        cls.fit( mb_X, mb_y )
    
        preds = cls.predict( X.loc[samples[test]] )
        test_labels = y[samples[test]]
        train_labels = y[samples[train]]

        s_test_balanced = balanced_accuracy_score(test_labels, preds)
        s_test_f1 = f1_score(test_labels, preds, average="weighted")

        s_train_balanced = balanced_accuracy_score(train_labels, cls.predict(mb_X))
        s_train_f1 = f1_score(train_labels, cls.predict(mb_X), average="weighted")

        s_full_balanced = balanced_accuracy_score(y[samples], cls.predict(X.loc[samples]))
        s_full_f1 = f1_score(y[samples], cls.predict(X.loc[samples]), average="weighted")

        preds_test_transfer = cls.predict( X_transfer.loc[samples[test]] )
        labels_test_transfer = y[samples[test]]

        preds_train_transfer = cls.predict( X_transfer.loc[samples[train]] )
        labels_train_transfer = y[samples[train]]
        
        s_transfer_test_balanced = balanced_accuracy_score(labels_test_transfer, preds_test_transfer)
        s_transfer_test_f1 = f1_score(labels_test_transfer, preds_test_transfer, average="weighted")
        s_transfer_train_balanced = balanced_accuracy_score(labels_train_transfer, preds_train_transfer)
        s_transfer_train_f1 = f1_score(labels_train_transfer, preds_train_transfer, average="weighted")
        
        def per_class_stats(y_true, y_pred):
            classes = sorted(np.unique(np.concatenate([y_true, y_pred])))
            cm = confusion_matrix(y_true, y_pred, labels=classes)

            recall_results = {}
            f1_results ={}
            ba_results = {}

            for i, label in enumerate(classes):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - (tp + fn + fp)
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                recall_results[label] = recall
                f1_results[label] = (2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0)
                ba_results[label] = 0.5 * (tpr + tnr)

            return recall_results, f1_results, ba_results


        transfer_test_rec, transfer_test_f1, transfer_test_ovrba = per_class_stats(labels_test_transfer, preds_test_transfer)
        transfer_train_rec, transfer_train_f1, transfer_train_ovrba = per_class_stats(labels_train_transfer, preds_train_transfer)

        fold_results = {
            "test_balanced": s_test_balanced, "test_f1": s_test_f1, 
            "train_balanced": s_train_balanced, "train_f1": s_train_f1, 
            "full_balanced": s_full_balanced, "full_f1": s_full_f1, 
            "transfer_test_balanced": s_transfer_test_balanced, "transfer_test_f1": s_transfer_test_f1,
            "transfer_train_balanced": s_transfer_train_balanced, "transfer_train_f1": s_transfer_train_f1}

        for class_label, score in transfer_test_ovrba.items():
            fold_results[f"transfer_test_ovrba_{class_label}"] = score

        for class_label, score in transfer_train_ovrba.items():
            fold_results[f"transfer_train_ovrba_{class_label}"] = score

        for class_label, score in transfer_test_rec.items():
            fold_results[f"transfer_test_recall_{class_label}"] = score

        for class_label, score in transfer_train_rec.items():
            fold_results[f"transfer_train_recall_{class_label}"] = score    

        for class_label, score in transfer_test_f1.items():
            fold_results[f"transfer_test_f1_{class_label}"] = score 

        for class_label, score in transfer_train_f1.items():
            fold_results[f"transfer_train_f1_{class_label}"] = score    

        scores.append(fold_results)
    return scores

def json_to_df(json_path:str):
    '''Creates a df from the JSON file containing model performance data generated by Figure_1_pancan_performance.py'''
    with open(json_path) as f:
        data = json.load(f)

    rows = []
    for model, cancers in data.items():
        seed = model.replace("gene_split_", "")
        for cancer, folds in cancers.items():
            for fold_i, fold in enumerate(folds):
                rows.append({"model": model, "seed": seed,
                            "cancer": cancer, "fold": fold_i, **fold})
    final_df = pd.DataFrame(rows)
    final_df["transfer_test_ratio"] = (final_df["transfer_test_balanced"] / final_df["test_balanced"]) # CREATE A RATIO OF BALANCED ACCURACY RECONSTRUCTED VS ORIGINAL
    return(final_df)


def rmsd(P, Q):
    """
    Calculate the standard RMSD between two sets of coordinates P and Q.
    P and Q must be numpy arrays of the same shape (N, D).
    """
    # Calculate the differences
    diff = P - Q
    # Square the differences, sum them, divide by the number of points, and take the square root
    rmsd_value = np.sqrt(np.sum(diff**2) / P.shape[0])
    return rmsd_value
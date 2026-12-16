
"""
Helper functions that are used by multiple notebooks
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from embkit.preprocessing import ExpMinMaxScaler, MinMaxScaler
from embkit.files import H5Reader
from embkit.preprocessing import get_dataset_nonzero_mask
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
import json 

# Global font rule: Helvetica everywhere, falling back to the closest available match
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]

# Global font size / spacing standardization for all figures
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["axes.titlesize"] = 10
plt.rcParams["xtick.labelsize"] = 8
plt.rcParams["ytick.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 8
plt.rcParams["axes.labelpad"] = 8

BASEDIR = os.path.dirname( __file__ ) + "/"

def load_expminmax_df(path):
    df = pd.read_csv(path, sep="\t", index_col=0)
    norm = ExpMinMaxScaler()
    norm.fit(df)
    normDF = pd.DataFrame( norm.transform(df), index=df.index, columns=df.columns )
    return normDF

def load_tcga_brca_rna(path="data/tcga.tumor.hugo.tsv"):
    tcgaTypes = pd.read_csv(BASEDIR + "data/gdan_labels.tsv", 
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
    tcgaDF = pd.read_csv(BASEDIR + "data/tcga.tumor.hugo.tsv", sep="\t", index_col=0)
    tcgaDF = tcgaDF.rename(index=lambda x:x[:12])
    tcgaDF = tcgaDF.loc[ ~tcgaDF.index.duplicated(keep="first") ]
    norm = ExpMinMaxScaler()
    norm.fit(tcgaDF)
    tcgaNormDF = pd.DataFrame( norm.transform(tcgaDF), index=tcgaDF.index, columns=tcgaDF.columns)
    return tcgaNormDF

def load_tcga_types():
    tcgaTypes = pd.read_csv(BASEDIR + "data/gdan_labels.tsv", 
                            sep="\t", index_col=0, 
                            header=None, names=["type"])["type"]
    return tcgaTypes    

def load_metabric_rna():
    metabricDF = pd.read_csv(BASEDIR+ "data/metabric.hugo.tsv", sep="\t", index_col=0)
    norm = MinMaxScaler()
    norm.fit(metabricDF)
    metabricNormDF = pd.DataFrame( norm.transform(metabricDF), index=metabricDF.index, columns=metabricDF.columns )
    return metabricNormDF

def load_metabric_subtypes():
    mbClinical = pd.read_csv(BASEDIR + "data/brca_metabric/data_clinical_patient.txt", sep="\t", index_col=0)[5:]
    mbSubtypes = mbClinical["Pam50 + Claudin-low subtype"].dropna()
    # remove subtypes not in TCGA
    mbSubtypes = mbSubtypes[ ~mbSubtypes.isin([ "claudin-low", "Normal", "NC" ])]
    return mbSubtypes

def load_tcga_brca_subtypes():
    tcgaBrcaTypes = {
        "BRCA_1":"LumA",
        "BRCA_2":"LumB",
        "BRCA_3":"Basal",
        "BRCA_4":"Her2",
        #"BRCA_5":"Normal"
    }
    tcgaTypes = pd.read_csv(BASEDIR + "data/gdan_labels.tsv", 
                            sep="\t", index_col=0, header=None, 
                            names=["type"])["type"]
    tcgaBrca = tcgaTypes[ tcgaTypes.str.startswith("BRCA") ].index
    return tcgaTypes[tcgaBrca].map(lambda x: tcgaBrcaTypes[x])

def get_brca_subtype_colors():
    return {'LumA': '#5F8BFB', 'LumB': '#DC1274', 'Basal': '#E76617', 'Her2': '#F3A808'}

def get_brca_subtype_order():
    return ['LumA', 'LumB', 'Basal', 'Her2']

def get_plot_options():
    return {
        "fullwidth": 6.0,
        "halfwidth": 2.75,
        "halfwidth_ext": 2.75,
        "thirdwidth": 2.0,
        "thirdwidth_gap": 1/3,
        "ylabel_margin": 0.4}


def set_ylabel_margin(ax, plot_width_in, margin_in=None, side="left"):
    '''Pins ax's y-axis label at a fixed distance in inches from the axes edge, instead of matplotlib's default labelpad-based placement '''
    if margin_in is None:
        margin_in = get_plot_options()["ylabel_margin"]
    frac = margin_in / plot_width_in
    x = -frac if side == "left" else 1 + frac
    ax.yaxis.set_label_coords(x, 0.5)

def get_label_colors(labels):
    """
    Builds a consistent categorical color map for an arbitrary set of labels
    (e.g. TCGA tissue types), sorted for a stable assignment across plots.
    """
    import seaborn as sns
    uniq = sorted(pd.unique(labels))
    palette = sns.color_palette("husl", len(uniq))
    return dict(zip(uniq, palette))

def get_datatype_colors():
    return {
        "iCluster":       "#4d4d4d",
        "Histology":      "#f669b3",
        "COCA":           "#999999",
        "Mutation":       "#42bffe",
        "mRNA":           "#f8a501",
        "Other":          "#e5e5e5",
        "Copy number":    "#20688b",
        "DNA Methylation":"#43cd80",
        "microRNA":       "#f67f04",
        "Multiple":       "#d63939"}  # https://www.sciencedirect.com/science/article/pii/S153561082400477X?via%3Dihub#fig4

def load_tcga_rppa():
    rppa_df = pd.read_csv(BASEDIR + "data/rppa.tsv", sep="\t", index_col=0)
    rppa_df = rppa_df.rename(index=lambda x:x[:12])
    norm = MinMaxScaler()
    norm.fit(rppa_df)
    rppa_df_norm = pd.DataFrame(norm.transform(rppa_df), index=rppa_df.index, columns=rppa_df.columns)
    return rppa_df_norm

def load_tcga_meth():
    h5f = H5Reader(BASEDIR + "data/tcga_HM450.hdf5", "hm450")
    # get_dataset_nonzero_mask iterates the H5Reader row by row, and each row access is its
    # own fresh HDF5 read (see embkit's H5Reader.__getitem__) -- over network-mounted storage
    # that's 10k+ separate round-trips. Bulk-read once instead and compute the same
    # zero-fraction mask vectorized over the array already in memory.
    data = np.squeeze(np.array(h5f[:]))
    mask = (data == 0.0).mean(axis=0) < 0.05
    meth_df = pd.DataFrame(
        data[:, mask].astype("float32"),
        index=h5f.index,
        columns=h5f.columns[mask])
    meth_df = meth_df.rename(index=lambda x: x[:12])
    meth_df = meth_df.loc[~meth_df.index.duplicated(keep="first")]
    return meth_df

def load_tcga_all():

    '''Loads and preps data for cross modality transfer.'''
    tcgaTypes = load_tcga_types()

    rna = load_tcga_rna()
    isect = tcgaTypes.index.intersection(rna.index)
    tcgaTypes = tcgaTypes[isect]

    meth = load_tcga_meth()
    isect = tcgaTypes.index.intersection(meth.index)
    tcgaTypes = tcgaTypes[isect]

    rppa = load_tcga_rppa()
    isect = tcgaTypes.index.intersection(rppa.index)
    tcgaTypes = tcgaTypes[isect]

    tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
    tissues = tissueMap.unique()
    rna = rna.loc[isect]
    meth = meth.loc[isect]
    rppa = rppa.loc[isect]

    return (rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap)

def sample_train(X, y, samples):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(kf.split(X.loc[samples], y[samples] ))

    scores = []
    for train, test in folds:
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier() #unseeded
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
    for fold_i, (train, test) in enumerate(tqdm(folds)):
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier() #unseeded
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

def sample_train_transfer_common(X, y, samples, X_transfer, seed):
    """
    Train a classifier on the given samples and evaluate on the test fold and the transfer set.
    Samples common to both sets are in samples parameter. X_transfer is the inputs from a transferd view of the dataset
    """

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(kf.split(X.loc[samples], y[samples] ))

    scores = []
    for fold_i, (train, test) in enumerate(tqdm(folds)):
        mb_X = X.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier(random_state= int(seed + fold_i))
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
            "transfer_train_balanced": s_transfer_train_balanced, "transfer_train_f1": s_transfer_train_f1})

    return scores

def sample_train_transfer_common_pc(X, y, samples, folds, transfer_frames, seed):
    """
    Train a classifier on the given samples and evaluate on the test fold and the transfer set.
    Samples common to both sets are in samples parameter. folds is the precomputed list of
    (train, test) position arrays for samples (e.g. from StratifiedKFold, computed by the caller
    so anchors for transfer_frames can be drawn from each fold's training samples up front).
    transfer_frames[fold_i] is the transferred view of the dataset for that fold.
    X may be a list of per-fold frames (for supervised embeddings retrained per fold).
    Also computes per-class metrics aggregated by tissue type.
    """

    scores = []
    for fold_i, (train, test) in enumerate(tqdm(folds)):
        Xf = X[fold_i] if isinstance(X, (list, tuple)) else X
        mb_X = Xf.loc[samples[train]]
        mb_y = y[samples[train]]
        cls = RandomForestClassifier(random_state= int(seed + fold_i))
        cls.fit(mb_X, mb_y)

        preds = cls.predict(Xf.loc[samples[test]])
        test_labels = y[samples[test]]
        train_labels = y[samples[train]]

        s_test_balanced = balanced_accuracy_score(test_labels, preds)
        s_test_f1 = f1_score(test_labels, preds, average="weighted")

        train_preds = cls.predict(mb_X)
        s_train_balanced = balanced_accuracy_score(train_labels, train_preds)
        s_train_f1 = f1_score(train_labels, train_preds, average="weighted")

        full_preds = cls.predict(Xf.loc[samples])
        s_full_balanced = balanced_accuracy_score(y[samples], full_preds)
        s_full_f1 = f1_score(y[samples], full_preds, average="weighted")

        X_transfer = transfer_frames[fold_i]

        preds_test_transfer = cls.predict(X_transfer.loc[samples[test]])
        labels_test_transfer = y[samples[test]]

        preds_train_transfer = cls.predict(X_transfer.loc[samples[train]])
        labels_train_transfer = y[samples[train]]

        s_transfer_test_balanced = balanced_accuracy_score(labels_test_transfer, preds_test_transfer)
        s_transfer_test_f1 = f1_score(labels_test_transfer, preds_test_transfer, average="weighted")
        s_transfer_train_balanced = balanced_accuracy_score(labels_train_transfer, preds_train_transfer)
        s_transfer_train_f1 = f1_score(labels_train_transfer, preds_train_transfer, average="weighted")

        def tissue_aggregated_stats(y_true, y_pred):
            """Compute per-class metrics and aggregate by tissue type."""
            classes = sorted(np.unique(y_true))
            cm = confusion_matrix(y_true, y_pred, labels=classes)
            
            tissue_agg = {}
            for i, label in enumerate(classes):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                
                tissue = label.split("_")[0]
                if tissue not in tissue_agg:
                    tissue_agg[tissue] = {"recalls": [], "f1s": []}
                tissue_agg[tissue]["recalls"].append(recall)
                tissue_agg[tissue]["f1s"].append(f1)
            
            tissue_metrics = {}
            for tissue, values in tissue_agg.items():
                tissue_metrics[tissue] = {
                    "recall": np.mean(values["recalls"]),
                    "f1": np.mean(values["f1s"])}
            return tissue_metrics

        test_per_class = tissue_aggregated_stats(test_labels, preds)
        train_per_class = tissue_aggregated_stats(train_labels, train_preds)
        transfer_test_per_class = tissue_aggregated_stats(labels_test_transfer, preds_test_transfer)
        transfer_train_per_class = tissue_aggregated_stats(labels_train_transfer, preds_train_transfer)

        scores.append({
            "test_balanced": s_test_balanced,
            "test_f1": s_test_f1,
            "test_per_class": test_per_class,
            "train_balanced": s_train_balanced,
            "train_f1": s_train_f1,
            "train_per_class": train_per_class,
            "full_balanced": s_full_balanced,
            "full_f1": s_full_f1,
            "transfer_test_balanced": s_transfer_test_balanced,
            "transfer_test_f1": s_transfer_test_f1,
            "transfer_test_per_class": transfer_test_per_class,
            "transfer_train_balanced": s_transfer_train_balanced,
            "transfer_train_f1": s_transfer_train_f1,
            "transfer_train_per_class": transfer_train_per_class})

    return scores

# If rerunning, alter train_rfs_calc_ba common() to save classifier for compute
def train_rfs_calc_ba(training_df, transfer_frames, tissues, tissueMap, tcgaTypes, folds_by_tissue, rand_seed):
    '''Trains RFs and calculates Balanced Accuracy for each tissue type.'''
    results = {}
    for t in tissues:
        curSet = tissueMap[tissueMap == t].index
        results[t] = sample_train_transfer_common_pc(training_df, tcgaTypes, curSet, folds_by_tissue[t], transfer_frames, rand_seed)
    return results

def json_to_df(json_path: str):
    '''Creates a df from the JSON file containing model performance data generated by Figure_1_pancan_performance.py'''
    with open(json_path) as f:
        data = json.load(f)

    rows = []
    for model, cancers in data.items():
        seed = model.replace("gene_split_", "")
        for cancer, folds in cancers.items():
            for fold_i, fold in enumerate(folds):
                row = {"model": model, "seed": seed, "cancer": cancer, "fold": fold_i}
                
                # Overall Stats
                row["test_balanced"] = fold.get("test_balanced")
                row["test_f1"] = fold.get("test_f1")
                row["train_balanced"] = fold.get("train_balanced")
                row["train_f1"] = fold.get("train_f1")
                row["full_balanced"] = fold.get("full_balanced")
                row["full_f1"] = fold.get("full_f1")
                row["transfer_test_balanced"] = fold.get("transfer_test_balanced")
                row["transfer_test_f1"] = fold.get("transfer_test_f1")
                row["transfer_train_balanced"] = fold.get("transfer_train_balanced")
                row["transfer_train_f1"] = fold.get("transfer_train_f1")
                
                for metric in ["test_per_class", "train_per_class", "transfer_test_per_class", "transfer_train_per_class"]:
                    if metric in fold:
                        per_class_data = fold[metric]
                        for tissue_label, tissue_metrics in per_class_data.items():
                            row[f"{metric}_{tissue_label}_recall"] = tissue_metrics.get("recall")
                            row[f"{metric}_{tissue_label}_f1"] = tissue_metrics.get("f1")
                
                rows.append(row)
    
    final_df = pd.DataFrame(rows)
    final_df["transfer_test_ratio"] = (final_df["transfer_test_balanced"] / final_df["test_balanced"])
    return final_df

def rmsd(P, Q): #From notebooks/calc_rmsd.ipynb
    """
    Calculates the Root Mean Squared Deviation (RMSD) between two sets of vectors P and Q.
    P and Q must have the same shape (N, D), where N is the number of points and D is the dimension.
    """
    # Calculate the differences, Square the differences, calculate the mean of the squared differences across all elements, and take the square root of the mean
    return np.sqrt(np.mean((P - Q) ** 2))

def calc_optimal_rmsd(jsonpath: str = "../results/gene_split/tcga_genesplit_alignment_learning_curve.json", data: dict = None, target_dim: int = None):
    '''Reports the best-case (all-points-as-anchors) RMSD ceiling per dim from an alignment learning curve doc.
        - jsonpath: path to a learning curve json (Ex: from genesplit_alignment_learning_curve.py or metabric_alignment_learning_curve.py). Ignored if data is passed.
        - data: already-loaded learning curve doc (Ex: the in-memory doc right after writing it out), skips the file read.
        - target_dim: if given and different from the globally RMSD-optimal dim, also reports the all-points RMSD and
            cross-fold Subtype Recognition at this specific dim (Ex: the dim used elsewhere in a figure/paragraph).'''
    if data is None:
        with open(jsonpath) as jsonfile:
            all_anchor_doc = json.load(jsonfile)
    else:
        all_anchor_doc = data

    all_anchor_rows = [
        {"dim": int(dim_str), "seed": seed_str, "rmsd": r["rmsd"]}
        for dim_str, seed_dict in all_anchor_doc["data"].items()
        for seed_str, records in seed_dict.items()
        for r in records if r["num_anchors"] == "all"]

    all_anchor_df = pd.DataFrame(all_anchor_rows)
    per_dim_rmsd = all_anchor_df.groupby("dim")["rmsd"].agg(["mean", "std", "count"]).sort_index()
    per_dim_rmsd["se"] = per_dim_rmsd["std"] / np.sqrt(per_dim_rmsd["count"])

    # "all_holdout" (per-fold training pool as anchors, scored on that fold's held-out test set) is the
    # classifier-scorable counterpart of "all" -- only present for gene-split docs, not metabric ones.
    holdout_ba_rows = [
        {"dim": int(dim_str), "seed": seed_str, "ba": r["ba"]}
        for dim_str, seed_dict in all_anchor_doc["data"].items()
        for seed_str, records in seed_dict.items()
        for r in records if r["num_anchors"] == "all_holdout" and r["ba"] is not None]
    holdout_ba_df = pd.DataFrame(holdout_ba_rows)

    def report_dim(dim, rmsd_desc):
        rmsd_mean, rmsd_se = per_dim_rmsd.loc[dim, "mean"], per_dim_rmsd.loc[dim, "se"]
        print(f"Given an alignment where all possible points have been mapped, {rmsd_desc} RMSD is {rmsd_mean:.4f} ± {rmsd_se:.4f} (SE, {dim} dims).")
        if not holdout_ba_df.empty and dim in holdout_ba_df["dim"].values:
            seed_ba = holdout_ba_df[holdout_ba_df["dim"] == dim].groupby("seed")["ba"].mean()
            ba_se = seed_ba.std() / np.sqrt(len(seed_ba))
            print(f"Cross-fold Subtype Recognition at that same alignment is {seed_ba.mean():.4f} ± {ba_se:.4f} (SE, {dim} dims).")

    optimal_dim = per_dim_rmsd["mean"].idxmin()
    report_dim(optimal_dim, "an optimal")
    if target_dim is not None and target_dim != optimal_dim:
        report_dim(target_dim, "the")

    return per_dim_rmsd

def outfile_save(fig, outfile, dpi = 300, bbox_inches = "tight", scale = 1.0, transparent = False):
    '''For all figures, creates dir if necessary, then saves to outfile.svg if passed.
    scale shrinks/grows the saved SVG's declared width/height while leaving its viewBox
    alone, uniformly rescaling everything (text, lines, geometry) at render time.
    transparent drops the opaque white background rect matplotlib paints by default.'''
    if outfile is not None:
        if not outfile.endswith(".svg"):
            outfile += ".svg"

        save_dir = os.path.dirname(outfile) # Make Dir if necessary
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        if hasattr(fig, 'savefig'):
            fig.savefig(outfile, dpi=dpi, bbox_inches=bbox_inches, format="svg", transparent=transparent)
        else:
            fig.write_image(outfile, format="svg")

        if scale != 1.0:
            with open(outfile) as f:
                svg = f.read()
            def _scale_attr(m):
                return f'{m.group(1)}="{float(m.group(2)) * scale:.4f}{m.group(3)}"'
            svg = re.sub(r'(width|height)="([\d.]+)(pt)?"', _scale_attr, svg, count=2)
            with open(outfile, "w") as f:
                f.write(svg)

        print(f"Saved Figure as {outfile}")

def pad_canvas_for_legend(fig, base_w, base_h, pad_in=0.05):
    '''Grows a fixed-size (base_w x base_h inch) figure to fully contain any extended items (legend), while keeping axes absolute size and position unchanged.'''
    fig.canvas.draw()
    axes_positions = {ax: ax.get_position() for ax in fig.axes}

    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    extra_left = max(0.0, -tight.x0) + pad_in
    extra_right = max(0.0, tight.x1 - base_w) + pad_in
    extra_bottom = max(0.0, -tight.y0) + pad_in
    extra_top = max(0.0, tight.y1 - base_h) + pad_in

    new_w = base_w + extra_left + extra_right
    new_h = base_h + extra_bottom + extra_top
    fig.set_size_inches(new_w, new_h)

    for ax, pos in axes_positions.items():
        left_in = extra_left + pos.x0 * base_w
        bottom_in = extra_bottom + pos.y0 * base_h
        width_in = pos.width * base_w
        height_in = pos.height * base_h
        ax.set_position([left_in / new_w, bottom_in / new_h, width_in / new_w, height_in / new_h])

    return new_w, new_h
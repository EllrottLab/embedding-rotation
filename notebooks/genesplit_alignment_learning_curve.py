#!/usr/bin/env python

from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale
import common
import torch
import pandas as pd
import numpy as np
import embkit.models.vae.vae
import json 
import argparse

np.random.seed(123) # Add a seed for reproducibility? Maybe not needed if just looking for trends...

# You can import this function or run this file directly to execute for genesplit embedding_rotation expceted directory structure.
def run_anchor_experiment(model1,
                          model2, 
                          experiment_range,
                          repeats,
                          align1,
                          align2,
                          cls_array,
                          df1,
                          df2,
                          tcga_subtypes,
                          df1_samples,
                          device,
                          dtype,
                          seed,
                          dim,
                          save_rotation:bool=False,
                          eval_samples=None):
    
    '''
    ### Run an anchor-based alignment experiment and evaluate classification performance. ###

    For each anchor count in experiment_range, and for a given latent dimensionality (dim) and random seed (seed), 
    this function repeatedly samples a subset of anchors, computes a Procrustes alignment between the encoded 
    representations of two models, maps data from model1 into model2’s space, decodes it, and reports balanced 
    accuracy (BA) using one or more provided classifiers.
    '''

    print("Running Anchor Experiment...")
    rows = []

    with torch.no_grad():
        df1Tensor = dataframe_tensor(df1, device=device, dtype=dtype)
        df2Tensor = dataframe_tensor(df2, device=device, dtype=dtype)
        model1Encoded = tensor_dataframe(model1.encoder(df1Tensor)[2], index=df1.index)
        model2Encoded = tensor_dataframe(model2.encoder(df2Tensor)[2], index=df2.index)

    for count in tqdm(experiment_range):
        for repnum, blah in enumerate(range(repeats)):
                
                # Do not need to check that anchors are in both
                #n_anchors = min(count, len(align1)) # Prevents asking for more anchors than available
                #idx = np.random.choice(len(align1), n_anchors, replace=False) # DO NOT USE SAME ANCHOR MORE THAN ONCE # Seed for reproducibility?

                n_anchors = min(count, len(align1))
                idx = np.random.choice(len(align1), n_anchors, replace=False)
        
                anchor1 = align1[idx]
                anchor2 = align2[idx]
                R, k = procrustes_scale(
                    model1Encoded.loc[anchor1].values,
                    model2Encoded.loc[anchor2].values)

                model1_rotate_tensor = dataframe_tensor(
                    ((model1Encoded.dot(R)) * k), 
                    device=device, 
                    dtype=dtype)
                
                model1_df2_full = tensor_dataframe(
                    model2.decoder(model1_rotate_tensor), 
                    index=df1.index, 
                    columns=df2.columns)

                to_eval = df1_samples # Can be overridden to only eval on test 
                if eval_samples is not None: 
                    to_eval = eval_samples 
                    
                model1X_full = model1_df2_full.loc[to_eval]
                model1Y = tcga_subtypes.loc[to_eval] 

                # chosen_anchors = json.dumps(idx.tolist()) # Save mem
                for clsnum, cls in enumerate(cls_array):
                    preds = cls.predict(model1X_full)
                    ba = float(balanced_accuracy_score(model1Y, preds))

                    row = {
                        "dim": dim,
                        "seed": seed,
                        "num_anchors": count,
                        #"repeat": repnum,
                        #"classifier": clsnum,
                        "ba": ba,
                        #"anchors": chosen_anchors, # save mem
                        "rotation": R.tolist() if save_rotation else None # save mem
                    }
                    rows.append(row)

                del model1_rotate_tensor # Clean up tensors to save mem
                del model1_df2_full
    
    df_long = pd.DataFrame(rows)
    #df_summary = df_long.groupby(["dim", "seed", "num_anchors"]) ["ba"].agg(mean_ba="mean", std_ba="std", n_scores="count").reset_index()
    return (df_long) # save mem

def argparse():
    parser = argparse.ArgumentParser(description=" \
    Saves the output from the following genesplit model anchor experiment to a single json file.\n\
    For each anchor count in experiment_range, and for a given latent dimensionality (dim) and random seed (seed),\
    this function repeatedly samples a subset of anchors, computes a Procrustes alignment between the encoded \
    representations of two models, maps data from model1 into model2’s space, decodes it, and reports balanced \
    accuracy (BA) using 20 trained classifiers.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 101112], help="Random seeds to use for model training and evaluation (Ex: 42, 123, 456, 789, 101112).")
    parser.add_argument("--dims", nargs="+", type=int, default=[64, 128, 256, 512, 768, 1024, 1280], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512, 768, 1024, 1280).")
    parser.add_argument("--repeats", type=int, default=30, help="Number of repeats per anchor count.")
    parser.add_argument("--experiment_range", nargs="+", type=int, default=list(range(10, 100, 5)) + list(range(100, 1050, 50)), help="List of anchor counts to evaluate (Ex: 10, 15, 20, ..., 100, 150, ..., 1000).")
    parser.add_argument("--save_rotation", type = bool, default = False, help="Whether to save the computed rotation matrices in the output JSON (Consumes Memory - Not Reccomended).")
    return parser.parse_args()


def __main__():
    args = argparse()
    device = get_device()
    dtype = torch.float32
    anchor_df_list = {}

    seeds = args.seeds #seeds = [42, 123, 456, 789, 101112]
    dims = args.dims #dims = [64, 128, 256, 512, 768, 1024, 1280]
    for snum, seed in enumerate(seeds):
        print(f"Running Experiment for Seed {seed} ({snum+1}/{len(seeds)})")

        print("Loading Data and Computing Alignment...")
        df1 = common.load_expminmax_df(f"../models/genesplit/gene_split_{seed}.set1.tsv").rename(index=lambda x: x[:12]) # Could add to argparse later
        df2 = common.load_expminmax_df(f"../models/genesplit/gene_split_{seed}.set2.tsv").rename(index=lambda x: x[:12])

        if df1.index.has_duplicates or df2.index.has_duplicates: # sanity check 
            raise ValueError("Duplicate sample IDs Found! Sample IDs must be unique for alignment.")

        shared_genes = df1.columns.intersection(df2.columns)
        if len(shared_genes) > 0:
            # both matrices share feat SHOULD BE THE CASE? 
            align1, align2, _ = matrix_spearman_alignment_linear(df1, df2)
            align1 = pd.Index(align1)
            align2 = pd.Index(align2)
        else:
            # direct sample-ID matching... artifact... del when finalizing
            shared_samples = df1.index.intersection(df2.index)
            align1 = pd.Index(shared_samples)
            align2 = pd.Index(shared_samples)

        if len(align1) == 0:
            raise ValueError("No sample anchors available between df1 and df2.")
        tcga_subtypes = common.load_tcga_brca_subtypes()
        df1_samples = df1.index.intersection(tcga_subtypes.index)
        df2_samples = df2.index.intersection(tcga_subtypes.index)
        df2x = df2.loc[df2_samples]
        df2y = tcga_subtypes.loc[df2_samples]

        mbXtrain, mbXtest, mbytrain, mbytest = train_test_split( df2x, df2y, test_size=0.2, random_state=seed) 

        print("Training Classifiers...")
        cls_array = []
        for i in tqdm(range(20)):
            clf = RandomForestClassifier(random_state=i) # Random State New
            clf.fit(mbXtrain, mbytrain)
            cls_array.append(clf)

        for dnum, dim in enumerate(dims): 
            print(f"Loading Models for {dim} Latent Dims ({dnum+1}/{len(dims)})")
            model1 = factory.load((f"../models/genesplit/gene_split_{seed}.set1.{dim}.model"), device=device).eval() # Could add to argparse later
            model2 = factory.load((f"../models/genesplit/gene_split_{seed}.set2.{dim}.model"), device=device).eval()  

            eval_samples = mbXtest.index.intersection(df1.index) #mapped to df1 index space
            if len(eval_samples) == 0:
                raise ValueError("No overlapping evaluation samples between mbXtest and df1.")

            df_long = run_anchor_experiment(model1=model1, 
                                    model2=model2, 
                                    experiment_range = args.experiment_range, 
                                    repeats= args.repeats,
                                    align1=align1,
                                    align2=align2,
                                    cls_array=cls_array,
                                    df1=df1,
                                    df2=df2,
                                    tcga_subtypes=tcga_subtypes,
                                    df1_samples=df1_samples,
                                    device=device,
                                    dtype=dtype,
                                    seed=seed,
                                    dim=dim,
                                    eval_samples=eval_samples, 
                                    save_rotation=args.save_rotation)
            
            print(f"Completed Dimension {dim} and Seed {seed}. Appending Results...")
            #anchor_df_list.append(df_long) # save mem
            #anchor_df_list[(seed, dim)] = df_long.to_dict() 
            anchor_df_list.setdefault(str(dim), {})[str(seed)] = df_long.to_dict(orient="records") # here...

    doc = {
        "description" : "Genesplit learning curves from increasing number of alignment points",
        "source" : "genesplit_alignment_learning_curve",
        "data" : anchor_df_list}
    
    with open("../results/tcga_genesplit_alignment_learning_curve.json", "w") as handle:
        json.dump(doc, handle)

if __name__ == "__main__":
    __main__()

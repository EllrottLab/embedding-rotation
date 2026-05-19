#!/usr/bin/env python
import json
import pandas as pd
import numpy as np
import common
import torch
import argparse 
from pathlib import Path
from glob import glob
from tqdm import tqdm

from embkit import dataframe_tensor, tensor_dataframe, get_device
from embkit.models import VAE
from embkit import factory
from embkit.align import matrix_spearman_alignment_linear, procrustes, procrustes_scale
np.random.seed(123)

BASEDIR = Path(__file__).parent
#torch.no_grad()
device = get_device()
dtype=torch.float32

def get_args():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-d", "--dims", nargs="+", type=int, default=["64","128","256","512","768","1024","1280"], help="Latent dimensions to evaluate (Ex: 64, 128, 256, 512).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/genesplit", help="Path to models/data directory")
    parser.add_argument("-r", "--rootname", type=str, default="gene_split_", help="Root part of the filename to build from (e.g. 'gene_split_').")
    parser.add_argument("-s", "--seeds", nargs="+", type=str, default=["42","123","456","789","101112"], help="Seeds to evaluate (Ex: 123 456).")
    parser.add_argument("--sets", nargs="+", default=["1", "2"], help="Filename set suffixes to use when building filenames (default: set1 set2).")
    parser.add_argument("--nodecode", action="store_true", help="RF trained and assessed in latent space without decoding (BA is expensive). RMSD metrics always computed (fast).")
    return parser.parse_args()

def main():
    args = get_args()
    dims = args.dims 
    nodecode = args.nodecode
    prefix = "nodecode_" if nodecode else ""
    tcgaTypes = common.load_tcga_types() # Load Once

    mapping = {}
    for seed in args.seeds:
        name = f"{args.rootname}{seed}"
        pathbase = [Path(args.models_dir) / f"{name}.set{s}.tsv" for s in args.sets]
        missing = [p for p in pathbase if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Expected files not found for {name}: {missing}")

        mapping[name] = pathbase

    (BASEDIR / f"../{prefix}results").mkdir(exist_ok=True, parents=True)
    dim_results = {dim: {} for dim in dims}
    dim_rmsd_results = {dim: {} for dim in dims}

    for name, pathbase in mapping.items():
        
        df1 = common.load_expminmax_df(pathbase[0]).rename(index=lambda x:x[:12])
        df2 = common.load_expminmax_df(pathbase[1]).rename(index=lambda x:x[:12])
        isect = tcgaTypes.index.intersection(df1.index)
        df1 = df1.loc[isect] # Only want common between dfs and TCGA
        df2 = df2.loc[isect] 

        df1Tensor = dataframe_tensor(df1).to(device)
        df2Tensor = dataframe_tensor(df2).to(device)

        tcgaTypes = tcgaTypes[isect]
        tissueMap = tcgaTypes.map(lambda x:x.split("_")[0])
        tissues = tissueMap.unique()

        for dim in dims:
            model1 = factory.load( (pathbase[0].parent / (pathbase[0].stem + f".{dim}.model")), device=device )
            model1._sampling = False # Deterministic. Should be set to False with eval (PR#62)
            model1.eval()

            model2 = factory.load( (pathbase[1].parent / (pathbase[1].stem + f".{dim}.model")), device=device )
            model2._sampling = False
            model2.eval()

            with torch.no_grad():
                df1Embedded = model1.encode( df1Tensor )
                df2Embedded = model2.encode( df2Tensor )
                pc_cols = [f"PC{i}" for i in range(df1Embedded.shape[1])]
                df1Embedded = pd.DataFrame(df1Embedded.cpu().numpy(), index=df1.index, columns=pc_cols)
                df2Embedded = pd.DataFrame(df2Embedded.cpu().numpy(), index=df2.index, columns=pc_cols)

            alignSet = np.random.choice( len(df1), 100) # Set Num Anchors Here
            R, k = procrustes_scale( df1Embedded.iloc[alignSet].values, df2Embedded.iloc[alignSet].values )

            df1EmbeddedRotated = torch.matmul( torch.tensor(df1Embedded.values, dtype=dtype).to(device), torch.tensor(R, dtype=dtype).to(device) ) * torch.tensor(k, dtype=dtype).to(device)

            with torch.no_grad(): # All Decoding
                df1EmbeddedDecoded = pd.DataFrame(model1.decoder(torch.tensor(df1Embedded.values, dtype=dtype).to(device)).cpu().numpy(), index=df1.index, columns=df1.columns)
                df2EmbeddedDecoded = pd.DataFrame(model2.decoder(torch.tensor(df2Embedded.values, dtype=dtype).to(device)).cpu().numpy(), index=df2.index, columns=df2.columns)
                df1EmbeddedRotatedDecoded = pd.DataFrame(model2.decoder(df1EmbeddedRotated).cpu().numpy(), index=df1.index, columns=df2.columns)
                df1EmbeddedRotatedDecodedOwn = pd.DataFrame(model1.decoder(df1EmbeddedRotated).cpu().numpy(), index=df1.index, columns=df1.columns)

                df1EmbeddedRotated = pd.DataFrame(df1EmbeddedRotated.cpu().numpy(), index=df1.index, columns=pc_cols)

            ### NOTATION: ##################
            # raw: Original Df Space       #
            # emb: Embedded (Latent)       #
            # rot: Procrustes Rotatde      #
            # dec: Decoded (Reconstructed) #
            # own: Own Decoder Used        #
            ################################
    
            rmsd_2raw_2embdec = [common.rmsd(df2.iloc[i].values, df2EmbeddedDecoded.iloc[i].values) for i in range(df2.shape[0])]
            rmsd_2raw_1embrotdec = [common.rmsd(df2.iloc[i].values, df1EmbeddedRotatedDecoded.iloc[i].values) for i in range(df2.shape[0])] #Standard
            rmsd_2emb_1embrot = [common.rmsd(df2Embedded.iloc[i].values, df1EmbeddedRotated.iloc[i].values) for i in range(df2.shape[0])] # Nodecode
            rmsd_2embdec_1embrotdec = [common.rmsd(df2EmbeddedDecoded.iloc[i].values, df1EmbeddedRotatedDecoded.iloc[i].values) for i in range(df2.shape[0])]
            rmsd_1embdec_1embrotdecown = [common.rmsd(df1EmbeddedDecoded.iloc[i].values, df1EmbeddedRotatedDecodedOwn.iloc[i].values) for i in range(df2.shape[0])]

            results = {}
            
            if nodecode:
                comp_dfs = (df2Embedded, df1EmbeddedRotated) # Embedded vs Embedded, Rotated

            else:
                comp_dfs = (df2, df1EmbeddedRotatedDecoded) # Raw vs Embedded, Rotated, Decoded (Transfer)
            
            for t in (tissues): 
                curSet = tissueMap[ tissueMap[ isect ] == t ].index
                r = common.sample_train_transfer_common_pc(comp_dfs[0], tcgaTypes, curSet, comp_dfs[1])
                results[t] = r

            dim_results[dim][name] = results
            dim_rmsd_results[dim][name] = pd.DataFrame({
                "rmsd_2raw_2embdec": rmsd_2raw_2embdec,
                "rmsd_2raw_1embrotdec": rmsd_2raw_1embrotdec,
                "rmsd_2emb_1embrot": rmsd_2emb_1embrot,
                "rmsd_2embdec_1embrotdec": rmsd_2embdec_1embrotdec,
                "rmsd_1embdec_1embrotdecown": rmsd_1embdec_1embrotdecown}, index=df2.index)

            del model1, model2 # CLEAR MEM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    all_rmsd_data = []
    for dim in dims:
        for seed_name, rmsd_df in dim_rmsd_results[dim].items():
            rmsd_df_copy = rmsd_df.copy()
            rmsd_df_copy['dim'] = dim  # Uncomment this!
            rmsd_df_copy['seed'] = seed_name
            rmsd_df_copy['sample'] = rmsd_df_copy.index
            all_rmsd_data.append(rmsd_df_copy)

    final_rmsd_df = pd.concat(all_rmsd_data, ignore_index=True)
    final_rmsd_df = final_rmsd_df[['dim', 'seed', 'sample', 'rmsd_2raw_2embdec', 'rmsd_2raw_1embrotdec', 'rmsd_2emb_1embrot', 'rmsd_2embdec_1embrotdec', 'rmsd_1embdec_1embrotdecown']]
    
    # Save each dim to its own TSV
    for dim in dims:
        dim_data = final_rmsd_df[final_rmsd_df['dim'] == dim]
        dim_data.to_csv(BASEDIR / f"../{prefix}results/tcga_genesplit_rmsd.{dim}.tsv", sep="\t", index=False)
    
    for dim in dims:
        with open(BASEDIR / f"../{prefix}results/tcga_genesplit.{dim}.json", "wt") as handle:
            json.dump(dim_results[dim], handle)

if __name__ == "__main__":
    main()
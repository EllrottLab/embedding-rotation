#!/usr/bin/env python

from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from embkit import dataframe_tensor, tensor_dataframe, get_device, factory
from embkit.align import matrix_spearman_alignment_linear, procrustes_scale_centered
import sys
import os
sys.path.append(os.path.abspath(".."))
import common
import torch
import pandas as pd
import numpy as np
import embkit.models.vae.vae
import json
import argparse
from scipy import stats
from statsmodels.stats.multitest import multipletests


def get_args():
    parser = argparse.ArgumentParser(description="Compare Procrustes rotation vs. quantile (linear) rescale for TCGA<->META cross-cohort transformation.")
    parser.add_argument("-td", "--tcga_to_meta_dim", type=int, default=512, help="Latent dimension of the tcga.brca.rna_tumor/metabric.rna_tumor models used for the tcga_to_meta direction.")
    parser.add_argument("-md", "--meta_to_tcga_dim", type=int, default=512, help="Latent dimension of the metabric.rna_tumor/tcga.brca.rna_tumor models used for the meta_to_tcga direction.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors per seed for Procrustes alignment.")
    parser.add_argument("-se", "--seeds", nargs="+", type=int, default=list(range(20)), help="Seeds for anchor-subset draws (robustness check that anchor choice isn't driving the result).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models directory")
    parser.add_argument("-q", "--quantile_range", nargs=2, type=float, default=[0.10, 0.90], help="Lower and upper quantiles for quantile rescaling.")
    parser.add_argument("-o", "--outfile", type=str, default="../results/cross_cohort/tcga_metabric_rotation_vs_linear_rmsd.json", help="Path to JSON file to write output to.")
    parser.add_argument("--savestats", action="store_true", help="Save the rotation-vs-quantile-rescale significance stats as TSV to ../results/reported_stats (flag).")
    return parser.parse_args()

def quantileRescale(source, target, upper = 0.90, lower = 0.10):
    '''Rescales source df to match the quantiles of the target df.''' # https://github.com/NCICCGPO/gdan-tmp-models/blob/main/tools/quantile_rescale.py
    targetRange = target.quantile([lower, upper])
    sourceRange = source.quantile([lower, upper])
    scale = (sourceRange.loc[upper] - sourceRange.loc[lower]) / (targetRange.loc[upper] - targetRange.loc[lower])
    shift = (sourceRange.loc[lower] / scale) - targetRange.loc[lower]
    scaleDF = source / scale - shift
    return scaleDF

def run_direction(direction, tcgaDF, mbDF, tcgaSubtypes, mbSubtypes, tcgaSamples, mbSamples, alignTCGA, alignMB, keep, dim, anchors, seeds, models_dir, q_upper, q_lower, device, dtype):
    print(f"Beginning comparison for {direction}...")
    if direction == "tcga_to_meta":
        sourceDF, targetDF = tcgaDF, mbDF
        sourceAlign, targetAlign = alignTCGA, alignMB
        sourceSubtypes, targetSubtypes = tcgaSubtypes, mbSubtypes
        sourceSamples, targetSamples = tcgaSamples, mbSamples
        source_prefix, target_prefix = "tcga.brca.rna_tumor", "metabric.rna_tumor"
    else:
        sourceDF, targetDF = mbDF, tcgaDF
        sourceAlign, targetAlign = alignMB, alignTCGA
        sourceSubtypes, targetSubtypes = mbSubtypes, tcgaSubtypes
        sourceSamples, targetSamples = mbSamples, tcgaSamples
        source_prefix, target_prefix = "metabric.rna_tumor", "tcga.brca.rna_tumor"

    pool_size = len(sourceAlign)

    print("Training target-cohort classifier for BA evaluation...")
    clf = RandomForestClassifier(random_state=123)
    clf.fit(targetDF[keep].loc[targetSamples], targetSubtypes[targetSamples])

    print("Computing quantile rescale RMSD/BA...")
    quantile_transformed = quantileRescale(sourceDF[keep], targetDF[keep], upper=q_upper, lower=q_lower)
    targetPoolTrue = targetDF[keep].loc[targetAlign].values
    quantile_rmsd = float(common.rmsd(quantile_transformed.loc[sourceAlign].values, targetPoolTrue))
    quantile_ba = float(balanced_accuracy_score(sourceSubtypes[sourceSamples], clf.predict(quantile_transformed.loc[sourceSamples])))
    print(f"\tQuantile RMSD: {quantile_rmsd:.4f}, Quantile BA: {quantile_ba:.4f}")

    print("Loading models and encoding...")
    sourceModel = factory.load(f"{models_dir}/{source_prefix}.{dim}.model", device=device, dtype=dtype).eval()
    #sourceModel._sampling = False
    sourceModel.eval()
    targetModel = factory.load(f"{models_dir}/{target_prefix}.{dim}.model", device=device, dtype=dtype).eval()
    #targetModel._sampling = False
    targetModel.eval()

    with torch.no_grad():
        sourceTensor = dataframe_tensor(sourceDF, device=device, dtype=dtype)
        targetTensor = dataframe_tensor(targetDF, device=device, dtype=dtype)
        sourceEncoded = tensor_dataframe(sourceModel.encoder(sourceTensor)[2], index=sourceDF.index)
        targetEncoded = tensor_dataframe(targetModel.encoder(targetTensor)[2], index=targetDF.index)

    sourcePoolEncoded = sourceEncoded.loc[sourceAlign]
    targetPoolEncoded = targetEncoded.loc[targetAlign]

    def align_rmsd_ba(anchor_pos):
        R, k, x, y, _ = procrustes_scale_centered(sourcePoolEncoded.iloc[anchor_pos], targetPoolEncoded.iloc[anchor_pos])

        rotatedTensor = dataframe_tensor(((sourceEncoded - x).dot(R)) * k + y, device=device, dtype=dtype)
        with torch.no_grad():
            decoded = tensor_dataframe(targetModel.decoder(rotatedTensor), index=sourceEncoded.index, columns=targetDF.columns)

        rmsd = float(common.rmsd(decoded.loc[sourceAlign, keep].values, targetPoolTrue))
        ba = float(balanced_accuracy_score(sourceSubtypes[sourceSamples], clf.predict(decoded.loc[sourceSamples, keep])))
        return rmsd, ba

    print("Computing floor (all anchors) RMSD/BA...")
    floor_rmsd, floor_ba = align_rmsd_ba(np.arange(pool_size))
    print(f"\tFloor RMSD: {floor_rmsd:.4f}, Floor BA: {floor_ba:.4f}")

    print(f"Computing rotation RMSD/BA across {len(seeds)} seeds (with {anchors} anchors)...")
    rotation_rmsds = []
    rotation_bas = []
    for seed in seeds:
        np.random.seed(seed)
        anchor_pos = np.random.choice(pool_size, anchors, replace=False)
        seed_rmsd, seed_ba = align_rmsd_ba(anchor_pos)
        rotation_rmsds.append(seed_rmsd)
        rotation_bas.append(seed_ba)
        print(f"\tSeed {seed}: RMSD {seed_rmsd:.4f}, BA {seed_ba:.4f}")
    print(f"\tRotation (across {len(seeds)} seeds): RMSD = {np.mean(rotation_rmsds):.4f} ± {np.std(rotation_rmsds, ddof=1):.4f} (SD), "
          f"BA = {np.mean(rotation_bas):.4f} ± {np.std(rotation_bas, ddof=1):.4f} (SD)")

    del sourceModel, targetModel
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dim": dim,
        "quantile_rmsd": quantile_rmsd,
        "quantile_ba": quantile_ba,
        "floor_rmsd": floor_rmsd,
        "floor_ba": floor_ba,
        "rotation_rmsd": rotation_rmsds,
        "rotation_rmsd_mean": float(np.mean(rotation_rmsds)),
        "rotation_rmsd_std": float(np.std(rotation_rmsds, ddof=1)),
        "rotation_ba": rotation_bas,
        "rotation_ba_mean": float(np.mean(rotation_bas)),
        "rotation_ba_std": float(np.std(rotation_bas, ddof=1)),
        "seeds": list(seeds),
        "num_anchors": anchors,
        "pool_size": pool_size}

def report_qr_stats(results, savestats=False):
    '''Per-direction/metric comparison of rotation (across seeds) vs. quantile rescale (deterministic)'''
    rows = []
    for direction, d in results.items():
        for metric in ["rmsd", "ba"]:
            seed_vals = pd.Series(d[f"rotation_{metric}"])
            quantile_val = d[f"quantile_{metric}"]
            rotation_mean = seed_vals.mean()
            rotation_std = seed_vals.std(ddof=1)
            t_stat, p_val = stats.ttest_1samp(seed_vals, quantile_val)
            rows.append({
                "direction": direction, "metric": metric, "n": len(seed_vals),
                "rotation_mean": rotation_mean, "rotation_std": rotation_std, "quantile": quantile_val,
                "diff": rotation_mean - quantile_val, "diff_se": seed_vals.sem(),
                "rel_diff_pct": (rotation_mean - quantile_val) / quantile_val * 100, # Same sign as diff, relative to quantile rescale
                "t": t_stat, "p": p_val,
                "cohen_d": (rotation_mean - quantile_val) / rotation_std})

    sig_df = pd.DataFrame(rows)
    for metric in ["rmsd", "ba"]:
        mask = sig_df["metric"] == metric
        sig_df.loc[mask, "p_holm"] = multipletests(sig_df.loc[mask, "p"], method="holm")[1]

    common.print_header("TCGA <-> METABRIC  Procrustes rotation vs quantile rescale", unit="rotation seed", spread="SD",
                        contrast="rotation - quantile", test="one-sample t vs fixed quantile value", p_adj="holm(2) within metric")
    common.print_table(["direction", "metric", "rotation", "SD", "quantile", "diff", "rel"],
                       [[r["direction"], r["metric"], common.fmt_num(r["rotation_mean"]), common.fmt_num(r["rotation_std"]), common.fmt_num(r["quantile"]),
                         common.fmt_num(r["diff"], signed=True), f"{r['rel_diff_pct']:+.1f}%"] for _, r in sig_df.iterrows()])
    common.print_table(["direction", "metric", "n", "t", "df", "p", "p_adj", "d"],
                       [[r["direction"], r["metric"], r["n"], f"{r['t']:.2f}", r["n"] - 1, common.fmt_p(r["p"]), common.fmt_p(r["p_holm"]), f"{r['cohen_d']:.2f}"]
                        for _, r in sig_df.iterrows()])

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        sig_df.to_csv("../results/reported_stats/tcga_to_meta_linear_stats.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/tcga_to_meta_linear_stats.tsv")

    return sig_df

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    outpath = args.outfile
    q_lower, q_upper = args.quantile_range
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    eps = 0.001 # Min quantile range required to keep a gene. Below this, quantileRescale's blows up (near-zero-IQR division).

    print("Loading data...")
    tcgaDF = common.load_tcga_brca_rna()
    mbDF = common.load_metabric_rna()
    tcgaSubtypes = common.load_tcga_brca_subtypes()
    mbSubtypes = common.load_metabric_subtypes()
    tcgaSamples = tcgaDF.index.intersection(tcgaSubtypes.index)
    mbSamples = mbDF.index.intersection(mbSubtypes.index)
    isect = tcgaDF.columns.intersection(mbDF.columns)

    tcgaRange = tcgaDF[isect].quantile([q_lower, q_upper])
    mbRange = mbDF[isect].quantile([q_lower, q_upper])
    zero_iqr = ((tcgaRange.loc[q_upper] - tcgaRange.loc[q_lower]) <= eps) | ((mbRange.loc[q_upper] - mbRange.loc[q_lower]) <= eps)
    keep = isect[~zero_iqr]
    print(f"Intersection size: {len(isect)}. Dropping {int(zero_iqr.sum())} gene(s) with a [{q_lower:.0%}, {q_upper:.0%}] quantile range = {eps} in either cohort.")

    print("Computing spearman rank correlation for anchor pool...")
    alignTCGA, alignMB, _ = matrix_spearman_alignment_linear(tcgaDF, mbDF)
    alignTCGA = pd.Index(alignTCGA)
    alignMB = pd.Index(alignMB)

    direction_dims = {"tcga_to_meta": args.tcga_to_meta_dim, "meta_to_tcga": args.meta_to_tcga_dim}

    results = {}
    for direction in ["tcga_to_meta", "meta_to_tcga"]:
        results[direction] = run_direction(
            direction=direction,
            tcgaDF=tcgaDF,
            mbDF=mbDF,
            tcgaSubtypes=tcgaSubtypes,
            mbSubtypes=mbSubtypes,
            tcgaSamples=tcgaSamples,
            mbSamples=mbSamples,
            alignTCGA=alignTCGA,
            alignMB=alignMB,
            keep=keep,
            dim=direction_dims[direction],
            anchors=args.anchors,
            seeds=args.seeds,
            models_dir=args.models_dir,
            q_upper=q_upper,
            q_lower=q_lower,
            device=device,
            dtype=dtype)

        try:
            doc = {
                "description": "Rotation (Procrustes) vs. quantile rescale RMSD/BA comparison for TCGA<->METABRIC, on shared non-zero-variance genes.",
                "source": "tcga_metabric_rotation_vs_linear",
                "n_genes": len(keep),
                "data": results}
            with open(outpath, "w") as handle:
                json.dump(doc, handle)
            print(f"Saved {outpath}")
        except Exception as e:
            print(f"Error writing {outpath}: {e}")

    report_qr_stats(results, savestats=args.savestats)

if __name__ == "__main__":
    __main__()
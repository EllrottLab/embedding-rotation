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
import subprocess
import tempfile
import shutil
from scipy import stats
from statsmodels.stats.multitest import multipletests

RSCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mbatch_ebnplus.R")


def get_args():
    parser = argparse.ArgumentParser(description="Compare Procrustes rotation vs. MBatch EBN+ (standard R implementation) for TCGA<->META cross-cohort transformation, on shared anchor draws.")
    parser.add_argument("-td", "--tcga_to_meta_dim", type=int, default=512, help="Latent dimension of the tcga.brca.rna_tumor/metabric.rna_tumor models used for the tcga_to_meta direction.")
    parser.add_argument("-md", "--meta_to_tcga_dim", type=int, default=256, help="Latent dimension of the metabric.rna_tumor/tcga.brca.rna_tumor models used for the meta_to_tcga direction.")
    parser.add_argument("-a", "--anchors", type=int, default=400, help="Number of anchors per seed, shared by Procrustes and EBN+ (EBN+ pseudo-replicates).")
    parser.add_argument("-se", "--seeds", nargs="+", type=int, default=list(range(20)), help="Seeds for anchor-subset draws. Each draw is used by both methods (paired comparison).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/allmodels", help="Path to models directory")
    parser.add_argument("-q", "--quantile_range", nargs=2, type=float, default=[0.10, 0.90], help="Quantile range for the gene filter (same filter as cross_cohort_transform_linear.py, so the gene set matches).")
    parser.add_argument("-o", "--outfile", type=str, default="../results/cross_cohort/tcga_metabric_rotation_vs_mbatch_rmsd.json", help="Path to JSON file to write output to.")
    parser.add_argument("--savestats", action="store_true", help="Save the rotation-vs-EBN+ significance stats as TSV to ../results/reported_stats (flag).")
    return parser.parse_args()

def write_matrix(df, workdir, prefix):
    '''Writes df (samples x genes) as float64 binary that R reads as genes x samples (column-major), plus its sample IDs.'''
    np.ascontiguousarray(df.values, dtype=np.float64).tofile(os.path.join(workdir, f"{prefix}.bin"))
    with open(os.path.join(workdir, f"{prefix}_samples.txt"), "w") as handle:
        handle.write("\n".join(df.index) + "\n")

def run_ebnplus(workdir, run_id, sourceAnchors, targetAnchors, sourceIndex, genes):
    '''Runs mbatch_ebnplus.R for one anchor draw; returns the corrected source (samples x genes).'''
    for side, ids in [("source", sourceAnchors), ("target", targetAnchors)]:
        with open(os.path.join(workdir, f"{run_id}_{side}_anchors.txt"), "w") as handle:
            handle.write("\n".join(ids) + "\n")
    subprocess.run(["Rscript", RSCRIPT, workdir, run_id], check=True, stdout=subprocess.DEVNULL)
    outpath = os.path.join(workdir, f"{run_id}_corrected.bin")
    values = np.fromfile(outpath, dtype=np.float64).reshape(len(sourceIndex), len(genes))
    os.remove(outpath)
    return pd.DataFrame(values, index=sourceIndex, columns=genes)

def run_direction(direction, tcgaDF, mbDF, tcgaSubtypes, mbSubtypes, tcgaSamples, mbSamples, alignTCGA, alignMB, keep, dim, anchors, seeds, models_dir, workdir, device, dtype):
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
    targetPoolTrue = targetDF[keep].loc[targetAlign].values

    print("Writing EBN+ input matrices...")
    with open(os.path.join(workdir, "genes.txt"), "w") as handle:
        handle.write("\n".join(keep) + "\n")
    write_matrix(sourceDF[keep], workdir, "source")
    write_matrix(targetDF[keep], workdir, "target")

    print("Loading models and encoding...")
    sourceModel = factory.load(f"{models_dir}/{source_prefix}.{dim}.model", device=device, dtype=dtype).eval()
    sourceModel.eval()
    targetModel = factory.load(f"{models_dir}/{target_prefix}.{dim}.model", device=device, dtype=dtype).eval()
    targetModel.eval()

    with torch.no_grad():
        sourceTensor = dataframe_tensor(sourceDF, device=device, dtype=dtype)
        targetTensor = dataframe_tensor(targetDF, device=device, dtype=dtype)
        sourceEncoded = tensor_dataframe(sourceModel.encoder(sourceTensor)[2], index=sourceDF.index)
        targetEncoded = tensor_dataframe(targetModel.encoder(targetTensor)[2], index=targetDF.index)

    sourcePoolEncoded = sourceEncoded.loc[sourceAlign]
    targetPoolEncoded = targetEncoded.loc[targetAlign]

    def rotation_rmsd_ba(anchor_pos):
        R, k, x, y, _ = procrustes_scale_centered(sourcePoolEncoded.iloc[anchor_pos], targetPoolEncoded.iloc[anchor_pos])

        rotatedTensor = dataframe_tensor(((sourceEncoded - x).dot(R)) * k + y, device=device, dtype=dtype)
        with torch.no_grad():
            decoded = tensor_dataframe(targetModel.decoder(rotatedTensor), index=sourceEncoded.index, columns=targetDF.columns)

        rmsd = float(common.rmsd(decoded.loc[sourceAlign, keep].values, targetPoolTrue))
        ba = float(balanced_accuracy_score(sourceSubtypes[sourceSamples], clf.predict(decoded.loc[sourceSamples, keep])))
        return rmsd, ba

    def ebnplus_rmsd_ba(anchor_pos, run_id):
        corrected = run_ebnplus(workdir, run_id, sourceAlign[anchor_pos], targetAlign[anchor_pos], sourceDF.index, keep)
        rmsd = float(common.rmsd(corrected.loc[sourceAlign].values, targetPoolTrue))
        ba = float(balanced_accuracy_score(sourceSubtypes[sourceSamples], clf.predict(corrected.loc[sourceSamples])))
        return rmsd, ba

    print("Computing floor (all anchors) RMSD/BA...")
    floor_rmsd, floor_ba = rotation_rmsd_ba(np.arange(pool_size))
    ebnp_floor_rmsd, ebnp_floor_ba = ebnplus_rmsd_ba(np.arange(pool_size), f"{direction}_floor")
    print(f"\tRotation floor RMSD: {floor_rmsd:.4f}, BA: {floor_ba:.4f}")
    print(f"\tEBN+ floor RMSD: {ebnp_floor_rmsd:.4f}, BA: {ebnp_floor_ba:.4f}")

    print(f"Computing rotation and EBN+ RMSD/BA across {len(seeds)} seeds (with {anchors} shared anchors)...")
    rotation_rmsds, rotation_bas = [], []
    ebnp_rmsds, ebnp_bas = [], []
    for seed in seeds:
        np.random.seed(seed)
        anchor_pos = np.random.choice(pool_size, anchors, replace=False)
        seed_rmsd, seed_ba = rotation_rmsd_ba(anchor_pos)
        seed_ebnp_rmsd, seed_ebnp_ba = ebnplus_rmsd_ba(anchor_pos, f"{direction}_seed{seed}")
        rotation_rmsds.append(seed_rmsd)
        rotation_bas.append(seed_ba)
        ebnp_rmsds.append(seed_ebnp_rmsd)
        ebnp_bas.append(seed_ebnp_ba)
        print(f"\tSeed {seed}: rotation RMSD {seed_rmsd:.4f}, BA {seed_ba:.4f} | EBN+ RMSD {seed_ebnp_rmsd:.4f}, BA {seed_ebnp_ba:.4f}")
    print(f"\tRotation (across {len(seeds)} seeds): RMSD = {np.mean(rotation_rmsds):.4f} ± {np.std(rotation_rmsds, ddof=1):.4f} (SD), "
          f"BA = {np.mean(rotation_bas):.4f} ± {np.std(rotation_bas, ddof=1):.4f} (SD)")
    print(f"\tEBN+ (across {len(seeds)} seeds): RMSD = {np.mean(ebnp_rmsds):.4f} ± {np.std(ebnp_rmsds, ddof=1):.4f} (SD), "
          f"BA = {np.mean(ebnp_bas):.4f} ± {np.std(ebnp_bas, ddof=1):.4f} (SD)")

    del sourceModel, targetModel
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dim": dim,
        "floor_rmsd": floor_rmsd,
        "floor_ba": floor_ba,
        "ebnp_floor_rmsd": ebnp_floor_rmsd,
        "ebnp_floor_ba": ebnp_floor_ba,
        "rotation_rmsd": rotation_rmsds,
        "rotation_rmsd_mean": float(np.mean(rotation_rmsds)),
        "rotation_rmsd_std": float(np.std(rotation_rmsds, ddof=1)),
        "rotation_ba": rotation_bas,
        "rotation_ba_mean": float(np.mean(rotation_bas)),
        "rotation_ba_std": float(np.std(rotation_bas, ddof=1)),
        "ebnp_rmsd": ebnp_rmsds,
        "ebnp_rmsd_mean": float(np.mean(ebnp_rmsds)),
        "ebnp_rmsd_std": float(np.std(ebnp_rmsds, ddof=1)),
        "ebnp_ba": ebnp_bas,
        "ebnp_ba_mean": float(np.mean(ebnp_bas)),
        "ebnp_ba_std": float(np.std(ebnp_bas, ddof=1)),
        "seeds": list(seeds),
        "num_anchors": anchors,
        "pool_size": pool_size}

def report_mbatch_stats(results, savestats=False):
    '''Per-direction/metric paired comparison of rotation vs. EBN+ across seeds (same anchor draw per seed)'''
    rows = []
    for direction, d in results.items():
        for metric in ["rmsd", "ba"]:
            rotation_vals = pd.Series(d[f"rotation_{metric}"])
            ebnp_vals = pd.Series(d[f"ebnp_{metric}"])
            diffs = rotation_vals - ebnp_vals
            t_stat, p_val = stats.ttest_rel(rotation_vals, ebnp_vals)
            rows.append({
                "direction": direction, "metric": metric, "n": len(diffs),
                "rotation_mean": rotation_vals.mean(), "rotation_std": rotation_vals.std(ddof=1),
                "ebnp_mean": ebnp_vals.mean(), "ebnp_std": ebnp_vals.std(ddof=1),
                "diff": diffs.mean(), "diff_se": diffs.sem(),
                "rel_diff_pct": diffs.mean() / ebnp_vals.mean() * 100, # Same sign as diff, relative to EBN+
                "t": t_stat, "p": p_val,
                "cohen_dz": diffs.mean() / diffs.std(ddof=1)})

    sig_df = pd.DataFrame(rows)
    for metric in ["rmsd", "ba"]:
        mask = sig_df["metric"] == metric
        sig_df.loc[mask, "p_holm"] = multipletests(sig_df.loc[mask, "p"], method="holm")[1]

    common.print_header("TCGA <-> METABRIC  Procrustes rotation vs MBatch EBN+", unit="anchor draw (seed)", spread="SD",
                        contrast="rotation - EBN+", test="paired t across seeds", p_adj="holm(2) within metric")
    common.print_table(["direction", "metric", "rotation", "SD", "EBN+", "SD", "diff", "rel"],
                       [[r["direction"], r["metric"], common.fmt_num(r["rotation_mean"]), common.fmt_num(r["rotation_std"]),
                         common.fmt_num(r["ebnp_mean"]), common.fmt_num(r["ebnp_std"]),
                         common.fmt_num(r["diff"], signed=True), f"{r['rel_diff_pct']:+.1f}%"] for _, r in sig_df.iterrows()])
    common.print_table(["direction", "metric", "n", "t", "df", "p", "p_adj", "dz"],
                       [[r["direction"], r["metric"], r["n"], f"{r['t']:.2f}", r["n"] - 1, common.fmt_p(r["p"]), common.fmt_p(r["p_holm"]), f"{r['cohen_dz']:.2f}"]
                        for _, r in sig_df.iterrows()])

    if savestats:
        os.makedirs("../results/reported_stats", exist_ok=True)
        sig_df.to_csv("../results/reported_stats/tcga_to_meta_mbatch_stats.tsv", sep="\t", index=False)
        print("Saved ../results/reported_stats/tcga_to_meta_mbatch_stats.tsv")

    return sig_df

def __main__():
    args = get_args()
    device = get_device()
    dtype = torch.float32
    outpath = args.outfile
    q_lower, q_upper = args.quantile_range
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    eps = 0.001 # Same gene filter as cross_cohort_transform_linear.py, so both comparisons use the same gene set.
    workdir = tempfile.mkdtemp(prefix="mbatch_", dir=os.environ.get("TMPDIR"))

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
            workdir=workdir,
            device=device,
            dtype=dtype)

        try:
            doc = {
                "description": "Rotation (Procrustes) vs. MBatch EBN+ RMSD/BA comparison for TCGA<->METABRIC on shared anchor draws, on shared non-zero-variance genes.",
                "source": "tcga_metabric_rotation_vs_mbatch",
                "n_genes": len(keep),
                "data": results}
            with open(outpath, "w") as handle:
                json.dump(doc, handle)
            print(f"Saved {outpath}")
        except Exception as e:
            print(f"Error writing {outpath}: {e}")

    shutil.rmtree(workdir)
    report_mbatch_stats(results, savestats=args.savestats)

if __name__ == "__main__":
    __main__()

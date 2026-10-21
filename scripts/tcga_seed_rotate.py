#!/usr/bin/env python

import os
import sys
sys.path.append(os.path.abspath(".."))
import argparse
from pathlib import Path
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import ttest_1samp
import common
from embkit import dataframe_tensor, get_device, factory
from embkit.align import procrustes_scale_centered
import embkit.models.vae.vae

BASEDIR = Path(__file__).parent
device = get_device()
dtype = torch.float32

def get_args():
    parser = argparse.ArgumentParser(description="Align multiple seed-model embeddings one seeded model and compare BRCA subtype recognition.")
    parser.add_argument("-b", "--base_seed", type=int, default=42, help="Seed whose embedding space is the alignment target, must match model. (default: 42).")
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=[123, 456, 789, 101112], help="Model seeds to rotate, must match models. (default: 123 456 789 101112).")
    parser.add_argument("-d", "--dim", type=int, default=1280, help="Latent dimension to evaluate (default: 1280).")
    parser.add_argument("-k", "--folds", type=int, default=5, help="Number of stratified CV folds (default: 5).")
    parser.add_argument("-m", "--models_dir", type=str, default="../models/seed_models", help="Path to models directory")
    parser.add_argument("-o", "--output_dir", type=str, default="../results/seed_alignment", help="Directory to save results.")
    parser.add_argument("--savestats", action="store_true", help="Save the per-seed/overall stats and paired t-test as TSVs to ../results/reported_stats (flag).")
    return parser.parse_args()


def main():
    args = get_args()
    dim = args.dim
    out_dir = BASEDIR / args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print("Loading data...")
    tcgarna = common.load_expminmax_df(BASEDIR / "../data/tcga.tumor.hugo.brca.tsv").rename(index=lambda x: x[:12])
    brca_sub = common.load_tcga_brca_subtypes() # BRCA only

    isect = brca_sub.index.intersection(tcgarna.index)
    tcgarna = tcgarna.loc[isect]
    brca_sub = brca_sub[isect]

    tensor = dataframe_tensor(tcgarna, device=device, dtype=dtype)

    print(f"Loading base model (seed {args.base_seed}) and encoding...")
    base_model = factory.load(f"{args.models_dir}/tcga.brca.rna_tumor_{args.base_seed}.{dim}.model", device=device, dtype=dtype)
    base_model._sampling = False # This is unnecessary, kept for consiatency with older scripts
    base_model.eval()
    with torch.no_grad():
        base_embedded = base_model.encode(tensor)

    pc_cols = [f"PC{i}" for i in range(base_embedded.shape[1])]
    base_df = pd.DataFrame(base_embedded.cpu().numpy(), index=tcgarna.index, columns=pc_cols)

    kf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.base_seed)
    folds = list(kf.split(tcgarna.index, brca_sub))
    fold_splits = []
    rows = []

    print(f"Training base-seed classifiers across {args.folds} folds...")
    for fold_i, (train_pos, test_pos) in enumerate(folds):
        train_samples = tcgarna.index[train_pos]
        test_samples = tcgarna.index[test_pos]

        clf = RandomForestClassifier(random_state=int(args.base_seed + fold_i)) # One classifier per fold, trained on the base seed and reused
        clf.fit(base_df.loc[train_samples], brca_sub[train_samples])
        ba_base = balanced_accuracy_score(brca_sub[test_samples], clf.predict(base_df.loc[test_samples]))

        fold_splits.append({"train_samples": train_samples, "test_samples": test_samples, "clf": clf})
        rows.append({"fold": fold_i, "seed": args.base_seed, "ba_base": ba_base, "ba_rotated": None})
        print(f"\tFold {fold_i}: ba_base={ba_base:.4f}")

    for seed in args.seeds:
        print(f"Rotating seed {seed} into base space...")
        seed_model = factory.load(f"{args.models_dir}/tcga.brca.rna_tumor_{seed}.{dim}.model", device=device, dtype=dtype)
        seed_model._sampling = False #
        seed_model.eval()
        with torch.no_grad():
            seed_embedded = seed_model.encode(tensor)

        seed_df = pd.DataFrame(seed_embedded.cpu().numpy(), index=tcgarna.index, columns=pc_cols)

        for fold_i, split in enumerate(fold_splits):
            train_samples, test_samples, clf = split["train_samples"], split["test_samples"], split["clf"]

            R, k, x, y, _ = procrustes_scale_centered(seed_df.loc[train_samples].values, base_df.loc[train_samples].values) #Rotation never sees held out
            R = torch.tensor(R, dtype=dtype).to(device)
            k = torch.tensor(k, dtype=dtype).to(device)
            x = torch.tensor(x, dtype=dtype).to(device)
            y = torch.tensor(y, dtype=dtype).to(device)
            seed_rotated = (torch.matmul(seed_embedded - x, R) * k) + y
            seed_rotated_df = pd.DataFrame(seed_rotated.cpu().numpy(), index=tcgarna.index, columns=base_df.columns)

            ba_base = rows[fold_i]["ba_base"]
            ba_rotated = balanced_accuracy_score(brca_sub[test_samples], clf.predict(seed_rotated_df.loc[test_samples]))
            rows.append({"fold": fold_i, "seed": seed, "ba_base": ba_base, "ba_rotated": ba_rotated})
            print(f"\tFold {fold_i}: ba_base={ba_base:.4f}, ba_rotated={ba_rotated:.4f}")

    results_df = pd.DataFrame(rows)[["fold", "seed", "ba_base", "ba_rotated"]]
    results_df.to_csv(out_dir / f"seed_alignment_ba.{dim}.csv", index=False) # Only save the final results
    print(f"Saved results to {out_dir / f'seed_alignment_ba.{dim}.csv'}")

    ### Formatting and Printing Results ###
    base_rows = results_df[results_df["seed"] == args.base_seed]
    seed_rows = results_df[results_df["seed"] != args.base_seed].copy()
    seed_rows["diff"] = seed_rows["ba_rotated"] - seed_rows["ba_base"]

    per_seed_stats = seed_rows.groupby("seed").agg(
        ba_base_mean=("ba_base", "mean"), ba_base_std=("ba_base", "std"),
        ba_rotated_mean=("ba_rotated", "mean"), ba_rotated_std=("ba_rotated", "std"),
        diff_mean=("diff", "mean"), diff_std=("diff", "std")).reset_index()

    overall_stats = pd.DataFrame([{
        "seed": "overall",
        "ba_base_mean": base_rows["ba_base"].mean(), "ba_base_std": base_rows["ba_base"].std(),
        "ba_rotated_mean": seed_rows["ba_rotated"].mean(), "ba_rotated_std": seed_rows["ba_rotated"].std(),
        "diff_mean": seed_rows["diff"].mean(), "diff_std": seed_rows["diff"].std()}])

    print("\n### SEED ALIGNMENT: BRCA SUBTYPE BA, ROTATED-SEED VS BASE-SEED ###")
    print(f"Per-seed (rotated into seed {args.base_seed}'s space, across {args.folds} folds):")
    for _, r in per_seed_stats.iterrows():
        print(f"  seed {r['seed']}: ba_rotated = {r['ba_rotated_mean']:.4f} ± {r['ba_rotated_std']:.4f} (SD), "
              f"diff vs. base = {r['diff_mean']:+.4f} ± {r['diff_std']:.4f} (SD)")

    print("\nOverall:")
    r = overall_stats.iloc[0]
    print(f"  ba_base (seed {args.base_seed})  = {r['ba_base_mean']:.4f} ± {r['ba_base_std']:.4f} (SD)")
    print(f"  ba_rotated (all seeds) = {r['ba_rotated_mean']:.4f} ± {r['ba_rotated_std']:.4f} (SD)")
    print(f"  diff                   = {r['diff_mean']:+.4f} ± {r['diff_std']:.4f} (SD)")

    # Seeds are the independent replicates, test the per-seed mean diffs
    test_result = ttest_1samp(per_seed_stats["diff_mean"], 0)
    t_stat, p_value = test_result.statistic, test_result.pvalue
    ci_low, ci_high = test_result.confidence_interval(0.95)
    n_seeds = len(per_seed_stats)
    diff_se = per_seed_stats["diff_mean"].sem() # Tested difference, SEM across per-seed mean diffs
    print(f"\nOne-sample t-test (per-seed mean diff vs. 0, n={n_seeds} seeds): t = {t_stat:.4f}, p = {p_value:.4g}, "
          f"95% CI = [{ci_low:+.4f}, {ci_high:+.4f}], diff = {per_seed_stats['diff_mean'].mean():+.4f} ± {diff_se:.4f} (SEM)")

    if args.savestats: # Save relevant stats
        os.makedirs(BASEDIR / "../results/reported_stats", exist_ok=True)
        combined_stats = pd.concat([per_seed_stats, overall_stats], ignore_index=True)
        combined_stats.to_csv(BASEDIR / "../results/reported_stats/seed_alignment_ba_stats.tsv", sep="\t", index=False)

        global_test = pd.DataFrame([{"comparison": "rotated_vs_base", "t": t_stat, "p": p_value, "n": n_seeds,
                                     "diff_mean": per_seed_stats["diff_mean"].mean(), "diff_se": diff_se, "ci_low": ci_low, "ci_high": ci_high}])
        global_test.to_csv(BASEDIR / "../results/reported_stats/seed_alignment_ba_global_test.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()

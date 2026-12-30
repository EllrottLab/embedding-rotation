#!/usr/bin/env python
# Attention-MIL pooling over GigaPath tile embeddings into a 768-dim per-patient
# vector, trained on subtype classification. Reuses cross_modality_matrix_common's fold
# membership so it matches cross_modality_matrix_transform.py's downstream split.

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.abspath(".."))
import common
import cross_modality_matrix_common as cc

BASEDIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST = os.path.join(BASEDIR, "..", "data", "gigapath_tile_embeddings", "manifest.csv")


def load_case_bags(manifest_path):
    manifest = pd.read_csv(manifest_path)
    ok = manifest[manifest["status"].isin(["ok", "skipped"])]
    return {case: group["out_path"].tolist() for case, group in ok.groupby("case_barcode")}


class BagDataset(Dataset):
    # No caching: decompressed the full tile set is well over 100GB, so workers
    # decompress bags on demand instead.
    def __init__(self, bags, cases, label_idx, max_tiles=None):
        self.bags = bags
        self.cases = list(cases)
        self.label_idx = label_idx
        self.max_tiles = max_tiles

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        case = self.cases[i]
        arrays = [np.load(p)["embeddings"] for p in self.bags[case]]
        tiles = torch.from_numpy(np.concatenate(arrays, axis=0))
        if self.max_tiles and len(tiles) > self.max_tiles:
            tiles = tiles[torch.randperm(len(tiles))[:self.max_tiles]]
        return case, tiles, int(self.label_idx[case])


def make_loader(dataset, shuffle, num_workers):
    return DataLoader(dataset, batch_size=None, shuffle=shuffle, num_workers=num_workers,
                      prefetch_factor=4 if num_workers else None,
                      persistent_workers=num_workers > 0, pin_memory=True)


class AttentionMILPooler(nn.Module):
    def __init__(self, tile_dim, out_dim, num_heads, n_classes, attn_dropout, head_dropout):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, out_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=out_dim, num_heads=num_heads, dropout=attn_dropout,
                                           kdim=tile_dim, vdim=tile_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(out_dim // 2, n_classes),
        )

    def forward(self, tiles, need_weights=False):
        pooled, attn_weights = self.attn(self.query, tiles, tiles, need_weights=need_weights)
        pooled = pooled.squeeze(1)
        logits = self.head(pooled)
        return logits, pooled, attn_weights


def get_args():
    parser = argparse.ArgumentParser(description="Train attention-MIL pooling over GigaPath tile bags for subtype classification.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4, help="Epochs without val BA improvement before stopping.")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--attn-dropout", type=float, default=0.1)
    parser.add_argument("--head-dropout", type=float, default=0.3)
    parser.add_argument("--class-weight-power", type=float, default=0.5, help="Class weight = count^-power; 1 is full inverse frequency, 0 is unweighted.")
    parser.add_argument("--max-tiles", type=int, default=1024, help="Random tiles per bag per training step.")
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--tile-dim", type=int, default=1536)
    parser.add_argument("--out-dim", type=int, default=768)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", default=os.path.join(BASEDIR, "..", "data", "gigapath_attn"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device(args.device)
    print(f"device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    bags = load_case_bags(args.manifest)
    tcga_types = common.load_tcga_types()
    tissue_map = tcga_types.map(lambda x: x.split("_")[0])

    tile_cases = pd.Index(sorted(bags)).intersection(tcga_types.index)
    # Folds must match the matrix transform's (built on the RNA master cohort) so this fold's test patients stay unseen downstream.
    master_cohort = cc.load_modality_table("rna", dim=64).index
    master_folds = cc.build_master_folds(tcga_types, tissue_map, master_cohort, seeds=[args.seed], n_splits=args.n_splits)

    train_cases, test_cases = [], []
    for tissue_folds in master_folds[args.seed].values():
        train_ids, test_ids = tissue_folds[args.fold]
        train_cases.extend(c for c in train_ids if c in bags)
        test_cases.extend(c for c in test_ids if c in bags)
    # Patients outside the master cohort are never evaluated by the matrix transform, so they are safe extra training data.
    train_cases.extend(c for c in tile_cases if c not in master_cohort)
    export_cases = tile_cases.intersection(master_cohort)

    label_enc = LabelEncoder().fit(tcga_types.loc[tile_cases])
    n_classes = len(label_enc.classes_)
    label_idx = dict(zip(tile_cases, label_enc.transform(tcga_types.loc[tile_cases])))
    class_tissue = np.array([c.split("_")[0] for c in label_enc.classes_])

    try:
        fit_cases, val_cases = train_test_split(train_cases, test_size=args.val_frac, random_state=args.seed,
                                                stratify=[label_idx[c] for c in train_cases])
    except ValueError:
        fit_cases, val_cases = train_test_split(train_cases, test_size=args.val_frac, random_state=args.seed)
    print(f"seed {args.seed} fold {args.fold}: fit {len(fit_cases)}, val {len(val_cases)}, test {len(test_cases)}, export {len(export_cases)}, {n_classes} classes")

    class_counts = pd.Series([label_idx[c] for c in fit_cases]).value_counts()
    class_weights = torch.ones(n_classes)
    for cls_idx, count in class_counts.items():
        class_weights[cls_idx] = count ** -args.class_weight_power
    class_weights = (class_weights / class_weights.mean()).to(device)

    model = AttentionMILPooler(args.tile_dim, args.out_dim, args.num_heads, n_classes,
                               args.attn_dropout, args.head_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    fit_loader = make_loader(BagDataset(bags, fit_cases, label_idx, args.max_tiles), True, args.num_workers)
    val_loader = make_loader(BagDataset(bags, val_cases, label_idx), False, args.num_workers)
    test_loader = make_loader(BagDataset(bags, test_cases, label_idx), False, args.num_workers)
    export_loader = make_loader(BagDataset(bags, export_cases, label_idx), False, args.num_workers)

    def predict(loader):
        cases, true, logits = [], [], []
        with torch.no_grad():
            for case, tiles, label in loader:
                logits.append(model(tiles.unsqueeze(0).to(device, non_blocking=True))[0].squeeze(0).cpu().numpy())
                cases.append(case)
                true.append(label)
        return cases, np.array(true), np.stack(logits)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"seed{args.seed}_fold{args.fold}")
    best_ba, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for _, tiles, label in fit_loader:
            tiles = tiles.unsqueeze(0).to(device, non_blocking=True)
            optimizer.zero_grad()
            logits, _, _ = model(tiles)
            loss = criterion(logits, torch.tensor([label], device=device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        _, val_true, val_logits = predict(val_loader)
        val_ba = balanced_accuracy_score(val_true, val_logits.argmax(1))
        print(f"epoch {epoch}: loss={total_loss / len(fit_cases):.4f} val_BA={val_ba:.4f}")

        if val_ba > best_ba:
            best_ba, best_state, bad_epochs = val_ba, copy.deepcopy(model.state_dict()), 0
            torch.save({"model_state": best_state, "classes": label_enc.classes_}, f"{stem}.model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch}, best val_BA={best_ba:.4f}")
                break

    model.load_state_dict(best_state)
    model.eval()

    cases, true, logits = predict(test_loader)
    pred = logits.argmax(1)
    true_tissue, pred_tissue = class_tissue[true], class_tissue[pred]

    # In-tissue argmax mirrors the matrix transform's per-tissue RFs, which only choose among that tissue's subtypes.
    masked_pred = np.array([np.where(class_tissue == true_tissue[i], logits[i], -np.inf).argmax() for i in range(len(true))])
    tissue_bas = {t: balanced_accuracy_score(true[true_tissue == t], masked_pred[true_tissue == t])
                  for t in np.unique(true_tissue) if len(np.unique(true[true_tissue == t])) > 1}
    print(f"test pan-cancer subtype BA: {balanced_accuracy_score(true, pred):.4f}")
    print(f"test tissue accuracy: {(true_tissue == pred_tissue).mean():.4f}")
    print(f"test mean per-tissue in-tissue subtype BA: {np.mean(list(tissue_bas.values())):.4f} over {len(tissue_bas)} tissues")
    print(pd.Series(tissue_bas).sort_values().round(3).to_string())

    pd.DataFrame({"case": cases, "true": label_enc.classes_[true], "pred": label_enc.classes_[pred],
                  "pred_in_tissue": label_enc.classes_[masked_pred]}).to_csv(f"{stem}.test_preds.tsv", sep="\t", index=False)

    rows = {}
    with torch.no_grad():
        for case, tiles, _ in export_loader:
            _, pooled, _ = model(tiles.unsqueeze(0).to(device, non_blocking=True))
            rows[case] = pooled.squeeze(0).cpu().numpy()
    out_df = pd.DataFrame.from_dict(rows, orient="index")
    out_df.columns = [str(c) for c in range(args.out_dim)]
    out_df.to_csv(f"{stem}.embeddings.tsv", sep="\t")
    print(f"wrote {len(out_df)} pooled embeddings -> {stem}.embeddings.tsv")


if __name__ == "__main__":
    main()

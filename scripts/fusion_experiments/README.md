# Rotation-transfer fusion: does a frozen RNA classifier gain anything from other modalities?

Per-cancer tumour subtype classification on 512-d autoencoder embeddings, asking a narrow
question: **if you rotate another modality into RNA's coordinate system, can a frozen RNA
classifier read it, and does fusing that reading with RNA's own predictions help?**

Everything this experiment needs is built by the scripts in this directory — encode, fit
rotations, evaluate, merge, plot. Nothing outside the directory is modified.

## The probe

A single RandomForest is trained on RNA embeddings only, then **frozen**. That same classifier
is applied via `predict_proba` to RPPA and methylation embeddings that are either left in their
native coordinates (`unrotated`) or mapped into RNA space with the `source @ R * k` transform
(`rotated`). The two probability vectors are then combined by a logistic stacker.

The frozen classifier is the whole point. If you instead *retrain* on each modality's own
embeddings, the classifier absorbs the rotation and the effect vanishes — rotation becomes a
no-op you cannot measure. Because this classifier never sees the source modality during
training, comparing the fused result before and after rotation is a valid probe.

Leakage-safety: the stacker is fit on out-of-fold probabilities from an inner stratified CV,
and the same inner classifiers score the auxiliary modality's validation rows.

## Method cells produced

`run_fusion_eval.py` emits exactly what the figures read, all at `probability_mode="raw"`,
`control="real"`:

| combination | space | fusion | meaning |
|---|---|---|---|
| `rna` | `reference` | `single` | the frozen RNA forest's own argmax |
| `rna` | `reference` | `stacked_lr` | RNA re-reading its own probabilities (recalibration floor) |
| `rna+rppa` | `unrotated` / `rotated` | `stacked_lr` | RPPA fused, before/after rotation |
| `rna+meth` | `unrotated` / `rotated` | `stacked_lr` | methylation fused, before/after rotation |
| `rna+rppa+meth` | `unrotated` / `rotated` | `stacked_lr` | both fused |

plus `native` rows: each modality scored by a forest trained on its **own** embeddings.

## Figures

Numbered in reading order, so the sequence is itself the argument:

| Figure | Shows |
|---|---|
| `F01_native_meth_vs_rna` | native methylation vs native RNA — which cancers methylation actually wins |
| `F02_sample_sizes` | cohort size and patients-per-class per cancer |
| `F03_decomposition_waterfall` | where the apparent fusion gain really comes from |
| `F04_contrib_meth_rotated` | methylation's per-cancer contribution, after rotation |
| `F05_contrib_meth_unrotated` | the same, without rotation |
| `F06_contrib_rppa_rotated` | RPPA's per-cancer contribution, after rotation |
| `F07_contrib_rppa_unrotated` | the same, without rotation |
| `F08_contrib_both_rotated` | both auxiliary modalities together, after rotation |
| `F09_contrib_both_unrotated` | the same, without rotation |
| `F10_significance_errorbars` | per-cancer significance of the methylation contribution (95% CI) |
| `F11_meth_advantage_vs_fusion` | native methylation advantage against realised fusion gain |


The headline result is **F03**. Most of the apparent fusion gain is not fusion: the large step
is `rna|single → rna|stacked_lr`, RNA re-reading its own probabilities and correcting the
forest's miscalibrated argmax. Rotated methylation adds only the small remainder, and only in
the few cancers where methylation genuinely out-classifies RNA.

## Running it

Environment: `pip install embkit`, plus numpy, pandas, scikit-learn, scipy, matplotlib, torch
and h5py. Only step 1 needs a GPU.

### 1. Build the inputs (GPU, ~3 min)

```bash
python scripts/fusion_experiments/prepare_inputs.py \
    --data-dir   /path/to/raw/matrices \
    --models-dir /path/to/trained/encoders \
    --output-dir scripts/fusion_experiments/outputs/inputs
```

or, on a cluster:

```bash
EMB_DATA_DIR=/path/to/raw/matrices \
EMB_MODELS_DIR=/path/to/trained/encoders \
sbatch scripts/fusion_experiments/slurm_prepare_inputs.sbatch
```

`--data-dir` must contain `tcga.tumor.hugo.tsv`, `gdan_labels.tsv`, `rppa.tsv` and
`tcga_HM450.hdf5`. `--models-dir` must contain `tcga.rna_tumor.512.model`,
`tcga.rppa_tumor.512.model` and `tcga.hm450_tumor.512.model`. Both flags are required with no
defaults — the data is not in the repository and its location is yours to choose. Missing files
are reported together, before any work starts.

Writes the three embedding archives, `sample_manifest.tsv`, `rotations.512.npz`,
`input_manifest.json` (shapes and sha256 digests, re-checked by later steps) and a `.complete`
marker written last, so a partial run is never consumed. The methylation matrix is read into
memory in full: observed peak was ~57 GB against the job's 96 GB request.

### 2. Evaluate, merge, plot (CPU)

```bash
bash scripts/fusion_experiments/submit_fusion_eval.sh      # 5-task array, ~1 min each

python scripts/fusion_experiments/merge_fusion_eval.py \
    --tasks-dir  scripts/fusion_experiments/outputs/metrics/tasks \
    --output-dir scripts/fusion_experiments/outputs/metrics

python scripts/fusion_experiments/make_fusion_figures.py \
    --results-dir scripts/fusion_experiments/outputs/metrics \
    --outdir      scripts/fusion_experiments/outputs/figures
```

`submit_fusion_eval.sh` refuses to submit if step 1 has not completed.

Everything lands under `outputs/{inputs,metrics,figures,logs}`. Only `outputs/inputs` is large
(~38 MB) and it is fully regenerable from step 1. Avoid naming any subdirectory `results`,
`work` or `models`: the repository's `.gitignore` matches those at any depth and they would
silently disappear.

### Options beyond the defaults

| Script | Flag | Purpose |
|---|---|---|
| `prepare_inputs.py` | `--seeds`, `--anchors` | rotation seeds and anchor count (defaults: five seeds, 400) |
| `run_fusion_eval.py` | `--cancers` | restrict to a subset — useful for a quick smoke test |
| | `--n-estimators`, `--rf-jobs` | forest size and per-forest parallelism |
| | `--rotations` | rotations archive, if not the one inside `--inputs-dir` |
| | `--skip-hash-check` | skip re-hashing inputs against `input_manifest.json` |
| `merge_fusion_eval.py` | `--rna-anchor`, `--rna-tolerance` | fail if the RNA-alone macro drifts (see below) |
| | `--expect-seeds` | how many seeds must be present before merging |
| `make_fusion_figures.py` | `--dpi` | figure resolution (default 300) |
| | `--fold-metrics`, `--native-summary` | read the two tables from explicit paths |

The Slurm wrappers honour `EMB_CONDA_ENV`, `EMB_INPUTS_DIR`, `EMB_METRICS_DIR`, and
`submit_fusion_eval.sh` additionally honours `EMB_ACCOUNT` and `EMB_PARTITION`.

## What you should see

Reference values from a complete five-seed run over 5,120 patients and 25 cancers:

| Method | Macro balanced accuracy |
|---|---|
| `rna \| reference \| single` | 0.7086 |
| `rna \| reference \| stacked_lr` | 0.7590 |
| `rna+meth \| unrotated \| stacked_lr` | 0.7554 |
| `rna+meth \| rotated \| stacked_lr` | 0.7612 |
| native RNA / methylation / RPPA | 0.7086 / 0.6047 / 0.5486 |

The F03 waterfall runs 0.709 → 0.759 → 0.755 → 0.761, with recalibration accounting for ~96%
of the total gain. Methylation beats RNA natively in three cancers: COADREAD, GEA and LGGGBM.

`merge_fusion_eval.py` prints the RNA-alone macro on every run. Pass it back as `--rna-anchor`
and the merge fails if the value drifts — a cheap guard against an accidental change to the
seeding or the split protocol.

## Files

| File | Role |
|---|---|
| `fusion_data.py` | cohort construction, normalization, encoder access |
| `prepare_inputs.py` | encodes the modalities and fits the rotations |
| `slurm_prepare_inputs.sbatch` | GPU job wrapping `prepare_inputs.py` |
| `fusion_core.py` | frozen-RNA bundle, logistic stacker, metrics, input validation |
| `run_fusion_eval.py` | scores one seed |
| `slurm_fusion_eval.sbatch` | five-task CPU array, one task per seed |
| `submit_fusion_eval.sh` | submits the array and prints the follow-up commands |
| `merge_fusion_eval.py` | merges the seeds into `fold_metrics.tsv` + `native_summary.tsv` |
| `make_fusion_figures.py` | renders F01–F11 |

## Why this doesn't reuse `common.py`

`fusion_data.py` builds the cohort itself rather than calling `common.load_tcga_all()`, which
covers the same ground. That is deliberate, for two reasons.

`common` resolves every path as `<repo>/data/...` with no override. Reusing it would mean
copying the source matrices — roughly 1.5 GB of RNA plus a 19 GB methylation store — into the
repository tree. Those files are not redistributable and are not in the repository, so the
location has to be a parameter, which is exactly what `--data-dir` provides. (The same gap
already affects the existing cross-modality scripts, which read `data/gdan_labels.tsv` and
`data/rppa.tsv`; neither file is tracked.)

The second reason is the encoder slot described below — `common` has no opinion on it, because
it does not encode.

Reconciling the two is straightforward and is not this experiment's job: give `common` a
data-directory override and these loaders collapse into thin wrappers around it.

## One subtlety worth knowing: the encoder slot

`model.encode()` is **not** stable across embkit releases. Some versions return the encoder's
hidden trunk activation rather than the latent mean. Both are 512-wide, so the wrong one loads
cleanly and yields plausible but different numbers — a silent failure.

`Encoder.forward` returns `(mu, logvar, z)` in every release, so slot 0 is always the latent
mean. `fusion_data.encode_mu()` reads that slot directly, which is correct regardless of which
version is installed, and `prepare_inputs.py` prints whether `model.encode()` agrees. If you
ever change the encoding path, keep that guard.

## Protocol and caveats

25 cancers, `StratifiedKFold(3, shuffle=True)` per cancer, 5 seeds → 15 evaluations per cancer.
Macro balanced accuracy is the unweighted mean over cancers of each cancer's mean, so a small
cancer counts as much as a large one. The seed-level standard error is roughly 0.003–0.004;
differences smaller than that are ties, not wins.

Figure colouring is derived from the data: the highlighted set is the cancers whose own
methylation forest beats their own RNA forest, computed from `native_summary.tsv`.

These are exploratory results, not unbiased generalization estimates:

- The encoders were trained on the **full cohort**, so the embeddings carry encoder-level
  leakage relative to the classifier's test folds.
- The 400-anchor rotation is underidentified at 512 dimensions, and its anchors are drawn from
  the whole cohort, so they **overlap patients in evaluation test folds**.
- Because it is underidentified, the fitted rotation matrix is not unique: two runs can produce
  visibly different `R` that act on the data identically (agreeing to ~1e-6). Rotated-RPPA
  results can therefore shift by ~1e-3 per cancer between runs — well under the seed-level
  standard error, but not bitwise stable. Rotated-methylation results are unaffected.
- Only the RandomForest base and the logistic stacker are covered here. The encoders,
  preprocessing and split protocol are held fixed throughout.

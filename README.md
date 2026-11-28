# WinMIL-OCT

Weakly supervised detection of endometrial neoplasia in volumetric catheter OCT with **self-supervised OCT encoders** and
**WinMIL**, window-based multiple-instance learning (MIL), with a linear window classifier.

Each uterine aspect is one OCT pull-back of 550–3,600 B-scans with a single pathology label. The pipeline:

1. **Self-supervised encoders (no labels).** A ViT-S/16 is trained on every B-scan, once for each image representation:
   - **Grayscale** (`configs/ssl/gray.yaml`): masked-image modelling, DINO/iBOT self-distillation and KoLeo, plus
     OCT-specific targets: attenuation, speckle statistics, depth profile, 23 morphometric descriptors, glandular and
     fibrous maps, and temporal neighbours.
   - **Pseudo-RGB** (`configs/ssl/prgb.yaml`; channels: fibrous map *F*, glandular map *G*, grayscale *B*):
     channel-decoupled masked modelling, DINO, ML-DoG, cross-channel and SVD-background targets, and temporal
     neighbours.
2. **Embeddings.** The frozen teacher's [CLS] token gives one 384-d vector per B-scan and encoder.
3. **WinMIL (the final model).**
   - **Fusion:** the grayscale and pseudo-RGB embeddings of each B-scan are concatenated (early fusion, 768-d).
   - **Instances:** every **window of 32 consecutive B-scans** (stride 16, about 0.8 mm of pull-back) is averaged
     into one instance, giving about 120 windows per aspect.
   - **Clinical variables:** four are appended to each window (BMI, prior invasive procedure, age, uterine length).
   - **Window classifier:** an L2 logistic regression scores every window, each window inheriting its aspect's
     label.
   - **Aspect probability:** the mean of the top 25% of window scores, Platt-calibrated on an inner 4-fold
     specimen-grouped cross-validation and averaged over five regularisation strengths. No hyper-parameter is
     selected on labels.
   - **Specimen probability:** the mean of the anterior and posterior aspects, averaged over 5 seeds.
4. **Evaluation:** leave-one-specimen-out cross-validation; specimen-level AUC with a 95% specimen-bootstrap CI;
   threshold metrics at 0.5; paired DeLong tests.
5. **Interpretation:** the window scores along the pull-back show where the evidence for a prediction comes from.

## Results (57 ex vivo specimens: 34 malignant, 23 benign)

Leave-one-specimen-out, 5 seeds averaged, fixed probability threshold 0.5:

| Model | AUC (95% CI) | AUC per seed | Accuracy | Balanced accuracy | Sensitivity | Specificity | PPV | NPV | Brier |
|---|---|---|---|---|---|---|---|---|---|
| WinMIL, early fusion, window 32 (`configs/mil/final.yaml`) | 0.930 (0.861–0.982) | 0.928 ± 0.002 | 0.877 | 0.869 | 0.912 | 0.826 | 0.886 | 0.864 | 0.112 |

Window-size sensitivity (same settings): AUC 0.917 (4 B-scans), 0.925 (8), 0.927 (16), **0.930 (32)**, 0.928 (64),
0.925 (128), 0.922 (256), 0.907 (512), 0.876 (1024), 0.830 (whole aspect as one instance).
The window size and the clinical-variable subset were chosen on this cohort, so treat these as internal estimates;
external validation is required.

## Installation

```bash
conda create -n winmil python=3.12 -y && conda activate winmil
pip install torch --index-url https://download.pytorch.org/whl/cu124     # pick the build for your GPU / CUDA
pip install -r requirements.txt
```

## Data layout

All paths are relative to the repository root (change them in the configs if your data lives elsewhere).

```
data/
  DS_singleChannel/<case>/<pid>_<anterior|posterior>_partition_<k>/<date>_<pid>_<aspect>_<frame>.png   grayscale, 128 x 256
  DS_threeChannels/   same tree, pseudo-RGB PNGs (R = fibrous F, G = glandular G, B = grayscale)
  specimen_aspect_labels.csv   patient_id, aspect, label (0 benign / 1 malignant), ...
  specimen_labels.csv          patient_id, label, ...
  patient_metadata.csv         PatientID, Position (Ant=0, Post=1), Parity, Menopause, BMI, Prior invasive procedure,
                               Progestin, Uterus length (cm), AGE   (one row per aspect)
```

The partition folders (`frame mod 20`) come from the original data export. They are only used to find the files;
the model orders B-scans by frame number.

## Running the pipeline

```bash
# 0. index and cache the data (once)
python scripts/00_build_manifest.py                  # -> data/manifest.csv (one row per B-scan)
python scripts/04_check_images.py --workers 8        # optional: list unreadable PNGs
python scripts/01_pack_cache.py --modality gray      # optional: uint8 memmaps, much faster training on Windows
python scripts/01_pack_cache.py --modality prgb      #   (then data.source: memmap in configs/ssl/base.yaml)
python scripts/02_precompute_svd_targets.py          # pseudo-RGB SVD-background targets
python scripts/03_precompute_descriptors.py --workers 8   # 23 morphometric descriptors (grayscale targets)

# 1. self-supervised pre-training (GPU; ~100 epochs each, resumable, auto-restart after crashes)
python scripts/10_train_ssl.py --config configs/ssl/gray.yaml     # -> runs/ssl/gray_physssl_v2
python scripts/10_train_ssl.py --config configs/ssl/prgb.yaml     # -> runs/ssl/prgb_structssl_v1

# 2. embeddings
python scripts/20_extract_embeddings.py --run runs/ssl/gray_physssl_v2      # -> bags/gray_physssl_v2_cls
python scripts/20_extract_embeddings.py --run runs/ssl/prgb_structssl_v1    # -> bags/prgb_structssl_v1_cls

# 3. WinMIL, leave-one-specimen-out, 5 seeds (CPU; set protocol.n_jobs to use more cores)
python scripts/30_run_winmil.py --config configs/mil/final.yaml --set protocol.n_jobs=8

# 4. results table, ROC, per-specimen probabilities
python scripts/31_evaluate.py --run runs/winmil/final_W32_concat_BRAU

# 5. localisation figure (B-scans + window-score profile along the pull-back)
python scripts/32_plot_localization.py --run runs/winmil/final_W32_concat_BRAU
python scripts/32_plot_localization.py --run runs/winmil/final_W32_concat_BRAU --all    # every aspect
```

On Windows `cmd`, write a loop as `for %s in (0 1 2) do ...`; the commands above need no loops.

### Variants and ablations

Every setting in `configs/mil/final.yaml` can be overridden from the command line; give each variant its own `name`:

```bash
python scripts/30_run_winmil.py --set name=W64 windows.window=64 windows.stride=32
python scripts/30_run_winmil.py --set name=gray_only "data.embedding_sets=[gray_physssl_v2_cls]"
python scripts/30_run_winmil.py --set name=no_clinical clinical.use=false
python scripts/30_run_winmil.py --set "name=clinical_BAU" "clinical.features=[B,A,U]"
python scripts/31_evaluate.py --run runs/winmil/final_W32_concat_BRAU runs/winmil/W64 runs/winmil/no_clinical
```
With several runs, `31_evaluate.py` adds a paired DeLong p-value against the first (or `--ref`).

### Nested selection of the window size

Every run also writes `seed_<k>/inner_cv.csv`: the inner-CV AUC on the training specimens of each outer fold.
`33_nested_selection.py` picks, inside every outer fold, the candidate with the best inner AUC and keeps its
prediction for the held-out specimen, so the window size is chosen without seeing the test specimen:

```bash
for W in 8 16 32 64 128 256 512; do
  python scripts/30_run_winmil.py --set name=W${W} windows.window=$W windows.stride=$((W/2))
done
python scripts/33_nested_selection.py --runs runs/winmil/W{8,16,32,64,128,256,512} --name nested_window
python scripts/31_evaluate.py --run runs/winmil/nested_window runs/winmil/final_W32_concat_BRAU
```

### Comparison with MIL baselines

`scripts/40_baselines.py` trains mean and max pooling, ABMIL, DSMIL, CLAM-SB, TransMIL, loss-based attention MIL, BiGRU,
BiLSTM and a temporal 1D-CNN on exactly the same windows, clinical variables, folds and seeds. Their learning rate,
dropout and stopping epoch are tuned by inner cross-validation inside each training fold. It needs a GPU and a long
run (17 trainings per fold and model); it resumes after interruption.

```bash
python scripts/40_baselines.py --models transmil bilstm bigru tcn1d mean_pool      # two processes share a GPU well
python scripts/40_baselines.py --models max_pool abmil dsmil clam_sb lossattn
python scripts/40_baselines.py --table-only            # table incl. the proposed model and DeLong p-values
```

## Outputs

| Path | Content |
|---|---|
| `runs/ssl/<name>/` | SSL checkpoints (`encoder_final.pth`, `checkpoints/`), config, logs |
| `bags/<set>/` | `embeddings.npy` (N B-scans × 384, float16), `manifest.csv`, `info.json` |
| `runs/winmil/<name>/seed_<k>/predictions.csv` | out-of-fold P(malignant) per aspect |
| `runs/winmil/<name>/seed_<k>/window_scores.csv` | score of every window of every held-out aspect |
| `runs/winmil/<name>/summary/` | `results_table.md/.csv`, `summary.json`, `specimen_predictions.csv`, `roc.png/.pdf` |
| `runs/winmil/<name>/figures/localization/` | localisation figures |
| `runs/baselines/<name>_innercv/` | baseline predictions and `_table/baseline_table.md` |

## Repository structure

```
winmil/
  config.py              YAML configs with _base_ inheritance and --set overrides
  data/                  manifest, B-scan dataset (PNG or memmap), morphometric descriptors
  ssl/                   ViT encoder, augmentations, masking, targets, heads, SSL models and trainer
  mil/
    windows.py           embeddings -> window instances
    model.py             WinMIL: window classifier, top-25% aggregation, Platt calibration, C-ensemble
    metadata.py          clinical variables (short codes, scaled on the training fold)
    evaluate.py          seed ensemble, AUC + bootstrap CI, threshold metrics, DeLong
    baselines.py         MIL / sequence baselines (comparison only)
configs/ssl/             base.yaml, gray.yaml (final grayscale encoder), prgb.yaml (pseudo-RGB encoder)
configs/mil/final.yaml   the final WinMIL model
scripts/                 00-04 data, 10 SSL, 20 embeddings, 30-32 model / evaluation / figures, 40 baselines
```

## Reproducibility notes

- **Leakage control.** All supervised steps are fitted on the training specimens of each outer fold only: feature
  scaling, clinical-variable scaling, the window classifier and Platt calibration. Both aspects of a specimen are
  always held out together.
- **Transductive pre-training.** The SSL encoders see the images (never the labels) of all specimens, including the
  held-out ones.
- **What the seed changes.** In WinMIL, the seed only changes the inner cross-validation split used
  for calibration, so seed-to-seed variation is small.
- **Determinism.** Results do not depend on `protocol.n_jobs`. Numbers can differ in the third decimal between
  machines and library versions.

## Citation

> *Manuscript in preparation.* Please cite the accompanying paper when it is available.

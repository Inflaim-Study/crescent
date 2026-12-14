# SurvivEHR-SFT

A causal Transformer over the event history up to the index, trained from scratch on the same supervised outcomes as CRESCENT. At each position, static context and a sinusoidal age-in-days encoding are added to half the sum of the event identity (including its type) and an event-specific value embedding (CRP standardised from training histories). The final index token attends to earlier events, and two supervised heads map its representation to piecewise-exponential condition and death rates over the shared 22-interval grid. It is trained on the exact six-month delayed-entry post-entry likelihood (`1.0 * disease NLL + 0.10 * death NLL`) and selected by minimum validation joint NLL. This is a local, task-specific adaptation of [SurvivEHR](https://github.com/cwlgadd/SurvivEHR) ([Gadd et al., 2026](https://doi.org/10.1038/s41746-026-02709-z), especially equations 4–6). It does not use the released model or any external weights, and the published generative next-event objective is omitted.

## Stages

| # | File | Notebook cells | What it does |
| :--- | :--- | :--- | :--- |
| 1 | `config.py` | 2 | Locates and hash-checks the prepared splits, sets the delayed-entry contract and SurvivEHR-SFT hyperparameters |
| 2 | `data.py` | 4, 6, 8 | Builds model samples and targets from the prepared train/validation/test files, writes provenance, and builds dataloaders |
| 3 | `model.py` | 10 | Defines the static encoder, causal Transformer, index-token readout, rate heads, and forward checks |
| 4 | `train.py` | 13 | Trains for 25,000 updates with EMA weights and selects the best validation NLL checkpoint |
| 5 | `ensemble.py` | 17 | Optional seed ensemble; does nothing unless `SURVIVEHR_SFT_ENSEMBLE_RUN_DIRS` is set |
| 6 | `evaluate.py` | 20, 22, 25, 27, 29 | Runs locked test scoring, dense-grid metrics, participant bootstrap, calibration export, and Figure 2 panel inputs |

## Requirements

- **Inputs:** the prepared `train.csv`, `val.csv` and `test.csv` splits built with `data_preparation/` (`CRESCENT_PREPARED_DATA_DIR`, default `splits_229950_one_month_cap`). For the same condition list and order as CRESCENT, set `CRESCENT_CONDITION_LIST` to `runs/CRESCENT_Final/canonical_target_metadata.json`.
- **Extra packages:** none beyond the CRESCENT environment (`torch`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `numba`).
- **Hardware:** a single NVIDIA GPU (CUDA).

## Running

Run from the repository root using a fresh output folder:

```bash
export CRESCENT_PREPARED_DATA_DIR=/path/to/prepared_splits
export CRESCENT_CONDITION_LIST=runs/CRESCENT_Final/canonical_target_metadata.json
export SURVIVEHR_SFT_OUTPUT=runs/survivehr_sft
python run_comparator.py survivehr_sft
```

Optional seed ensemble: train further runs with different `CRESCENT_SEED` values into separate output folders, then rerun with the other finished run folders listed:

```bash
export CRESCENT_SEED=43
export SURVIVEHR_SFT_OUTPUT=runs/survivehr_sft_seed43
python run_comparator.py survivehr_sft

export CRESCENT_SEED=42
export SURVIVEHR_SFT_OUTPUT=runs/survivehr_sft_ensemble
export SURVIVEHR_SFT_ENSEMBLE_RUN_DIRS=runs/survivehr_sft_seed43
python run_comparator.py survivehr_sft
```

## Key settings

| Setting | Default | Where set |
| :--- | :--- | :--- |
| Layers / width / heads / feed-forward | `3` / `128` / `16` / `512` | `cfg` in `config.py` (`CRESCENT_N_HEADS`) |
| Static width / maximum history events | `64` / `25` (plus the index token) | `cfg.D_STATIC`, `cfg.FULL_SEQUENCE_MAX_EVENTS` |
| Condition / death head hidden width | `64` / `128` | `cfg.HAZARD_HEAD_HIDDEN_DIM`, `cfg.DEATH_HEAD_HIDDEN_DIM` |
| Dropout (encoder and heads / death head) | `0.10` / `0.20` | `CRESCENT_DROPOUT` (overrides all) |
| Event masking | `0.10` | `CRESCENT_EVENT_MASK_PROB` |
| Updates / validation NLL cadence / warm-up | `25000` / every `1000` / `1000` updates | `A10_CANONICAL_MAX_ITERATIONS`, `A10_CANONICAL_VALIDATION_INTERVAL`, `A10_CANONICAL_WARMUP_ITERATIONS` |
| Batch size / LR / weight decay / EMA | `128` / `8e-5` / `0.05` / `0.999` | `CRESCENT_BATCH_SIZE`, `CRESCENT_LR`, `CRESCENT_WEIGHT_DECAY`, `CRESCENT_EMA_DECAY` |
| Random seed | `42` | `CRESCENT_SEED` |
| Minimum training cases per condition | `100` | `CRESCENT_MIN_TRAIN_PARTICIPANTS_PER_CONDITION` |
| Device | `cuda:0` (no CPU fallback) | `cfg.DEVICE` in `config.py` |
| Figure export overrides | Optional | `FIG2_COLOR_KEY_SOURCE`, `FIG2_COMPARATOR_METRICS_PATH` |

## Outputs

Written under `runs/survivehr_sft` (git-ignored; contains participant-level data and must not be committed):
- **Checkpoints:** `best_model_by_val_loss.pt`, `last_model.pt`
- **Model inputs and provenance:** `canonical_{train,val,test}_samples.pkl`, `canonical_target_metadata.json`, `model_input_manifest.json`
- **Test predictions (participant-level):** `test_prediction_arrays_death_adjusted.npz`, `test_dense_prediction_arrays_for_integrated_metrics.npz`
- **Metric tables & bootstrap CIs:** `test_per_condition_metrics_by_horizon.csv`, `test_integrated_metrics_by_condition.csv`, `test_macro_metrics_with_ci.csv`, `test_bootstrap_replicates_metrics.csv.gz`
- **Calibration & Figure 2 inputs:** `figure2_revised_inputs_2yr/`

## Notes

- Unlike the other comparators, this one builds its model samples from the prepared splits rather than reading them from `runs/CRESCENT_Final`. Set `CRESCENT_CONDITION_LIST` as above so the targets match CRESCENT exactly.
- The output folder must be new; set `SURVIVEHR_SFT_ALLOW_EXISTING_RUN_DIR=1` only to reuse one deliberately.
- By default, the Figure 2 export reads the colour key from `runs/CRESCENT_Final/figure2_revised_inputs_2yr/` and the panel H comparator metrics from `runs/delphi_2m/`.
- Must be run from the repository root so the default relative paths resolve.
- This comparator runs its own copy of the competing-risk evaluation code.

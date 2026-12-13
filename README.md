# Hankel-DMD vs LSTM for Multivariate Machine Degradation Forecasting

Research scaffold, preprocessing, baselines, Hankel-DMD, and LSTM pipeline (Stages 1–5) for comparing **Hankel Dynamic Mode Decomposition (Hankel-DMD)** against **LSTM** models on multivariate engine degradation trajectories from the **NASA C-MAPSS** turbofan engine simulation dataset (`FD001`–`FD004`).

## Project Structure

```text
hankel-vs-lstm/
├── README.md
├── .gitignore
├── pyproject.toml                       # Pinned dependencies (numpy..pydmd, torch==2.14.1+cu130)
├── configs/
│   ├── base.yaml                        # Seeds, paths, FD001-FD004 config, regimes, windowing, LSTM
│   ├── sensors_common.yaml              # Regime-normalized train-only common & union sensor sets
│   ├── hankel_dmd_best.yaml             # Tuned Stage 4 local & global Hankel-DMD configs
│   └── lstm_best.yaml                   # Tuned Stage 5 LSTM vs reference summary & training params
├── checkpoints/                         # PyTorch LSTM checkpoints (gitignored)
├── data/
│   ├── raw/                             # Raw C-MAPSS archive & txt files (gitignored), SOURCE.md
│   ├── processed/
│   │   ├── cmapss_unified.parquet       # Unified FD001-FD004 table (gitignored)
│   │   ├── cmapss_unified_summary.csv   # Tracked per-(dataset, source) summary & window counts
│   │   ├── regimes/                     # Fitted KMeans regime centroids & counts per seed (JSON)
│   │   ├── scalers/                     # Fitted per-(seed, regime, sensor) scalers + OOR counts
│   │   ├── sensor_selection.csv         # Stage 1 train-only FD001 sensor selection table
│   │   ├── sensor_selection_unified.csv # Stage 2 regime-normalized metrics across FD001-FD004
│   │   └── windows_summary.csv          # Window counts per (seed, dataset, source, split)
│   └── splits/
│       ├── fd001_split_seed{42..404}.json       # Stage 1 FD001 train_full-only splits (100 engines)
│       ├── cmapss_unified_split_seed{0..4}.json # Stage 1B stratified unified splits (1,416 engines)
│       └── fd00{1..4}_split_seed{0..4}.json     # Stage 1B per-dataset stratified splits (seeds 0-4)
├── notebooks/
│   ├── 01_eda_fd001.ipynb               # Stage 1 FD001 train-only EDA & sensor selection
│   └── 02_eda_expanded.ipynb            # Stage 1B FD001-FD004 EDA, regimes, & Tier B status
├── reports/
│   └── figures/                         # Saved EDA, DMD, LSTM curves, and all-model plots (PNG)
├── results/                             # Tracked CSV tuning, val, curve, and sanity tables
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                    # C-MAPSS parser, validator, unclipped RUL helpers
│   │   ├── unified.py                   # Unified FD001-FD004 Parquet builder & window counter
│   │   ├── splits.py                    # Engine-level & stratified splits + nested subsets
│   │   ├── regimes.py                   # Train-only KMeans (k=6) operating-regime clustering
│   │   ├── scaling.py                   # Train-only per-(regime, sensor) min-max scaling & inverse
│   │   ├── sensors.py                   # Cross-subset, cross-seed regime-normalized sensor selector
│   │   ├── windows.py                   # Lazy float32 window store & chunked (X, Y, regime) slicer
│   │   └── ncmapss.py                   # N-CMAPSS schema, X_v/theta guardrails, flight aggregator
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py                      # Abstract Forecaster contract
│   │   ├── baselines.py                 # Persistence & OLS LinearTrend baselines
│   │   ├── hankel_dmd.py                # Local & global Exact Hankel-DMD forecaster
│   │   └── lstm.py                      # PyTorch LSTMForecaster & lazy window stream wrapper
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── metrics.py                   # Normalized & original-scale MAE/RMSE/MAPE
│   │   ├── aggregation.py               # Engine-equal error accumulation & grouping
│   │   ├── timing.py                    # Wall-clock timing, peak memory, param count
│   │   ├── harness.py                   # Guarded run_evaluation harness
│   │   ├── run_baselines.py             # Stage 3 baseline tuning & 5-seed evaluation
│   │   ├── run_dmd.py                   # Stage 4 DMD tuning, ablation, & 5-seed evaluation
│   │   ├── plot_dmd_diagrams.py         # Diagrammatic Stage 4 Hankel-DMD figures
│   │   └── run_lstm.py                  # Stage 5 LSTM budget check, tuning, & 5-seed evaluation
│   └── utils/
│       ├── __init__.py
│       ├── config.py                    # Relative-path YAML config resolver
│       └── seed.py                      # Reproducible Python/NumPy/hash seed setup & logging
└── tests/
    ├── test_loader.py                   # Stage 1 loader, validation, and hand-checked RUL tests
    ├── test_splits.py                   # Stage 1 split disjointness, coverage, determinism, nesting
    ├── test_unified.py                  # Stage 1B unified counts, truncated life, stratification, N-CMAPSS
    ├── test_stage2.py                   # Stage 2 regimes, scalers, inverse round-trip, lazy windows
    ├── test_stage3.py                   # Stage 3 metrics, baselines, engine-equal aggregation, test guard
    ├── test_stage4.py                   # Stage 4 Hankel matrix, PyDMD agreement, isolation, stabilization
    └── test_stage5.py                   # Stage 5 LSTM shape, determinism, early stopping, val isolation
```

## Environment Setup

Stages 1–5 run on Python 3.11 inside `.venv` with pinned versions in `pyproject.toml` (`pydmd==2025.8.1` for Stage 4; `torch==2.14.1+cu130` for Stage 5 GPU/CPU).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## Reproducing Stage 5 LSTM

```powershell
# 1. Run 3-seed validation grid search (hidden {32,64,128} x lr {1e-3,3e-4} x dropout {0.0,0.2})
.\.venv\Scripts\python.exe -m src.eval.run_lstm --mode tune

# 2. Evaluate tuned LSTM across all 5 val seeds, save learning curves, sanity checks & plots
.\.venv\Scripts\python.exe -m src.eval.run_lstm --mode eval

# 3. Run complete test suite (Stages 1-5)
.\.venv\Scripts\python.exe -m pytest -v
```

- **Architecture & Streaming (`src/models/lstm.py`):** Input `(N, 30, F_in)` -> 1-layer `LSTM(hidden_size)` -> `Dropout(dropout)` on final hidden state -> `Linear(hidden_size, max_horizon * F_out)` -> `(N, 20, F_out)`, trained with normalized MSE loss, Adam, gradient norm clipping (`1.0`), early stopping (`patience=6`, `min_delta=1e-5`) strictly on val loss, and best weights restored. Mini-batches stream lazily per epoch via `StreamedWindowIterable` (never mixing engines, never writing materialized arrays).
- **Compute Budget (`stride_train=1`):** Probing `hidden_size=128` Epoch 1 on `NVIDIA GeForce RTX 5050 Laptop GPU` completed in **3.42s** (mean ~2.28s/epoch across final seeds) against the **600.0s** budget, so `stride_train=1` was preserved identically to Hankel-DMD Global.
- **Determinism Notes:** `set_torch_seed()` sets `PYTHONHASHSEED`, `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, and `torch.use_deterministic_algorithms(True, warn_only=True)`. Same-seed CPU/GPU runs match within floating-point tolerance (`atol=1e-6`), while `warn_only=True` logs any CUDA kernel without deterministic guarantees if triggered.

## Reproducing Stage 4 Hankel-DMD

```powershell
# Grid-search local & global Hankel-DMD on val (seeds 0-4), write configs/hankel_dmd_best.yaml,
# evaluate on full stride=1 val splits, run stabilization ablation, and plot comparisons
.\.venv\Scripts\python.exe -m src.eval.run_dmd

# Run complete test suite (Stages 1-4)
.\.venv\Scripts\python.exe -m pytest -v
```

- **Delay Stacking Convention (`src/models/hankel_dmd.py`):** Each delay state is stacked latest-first as `z_t = [x_t; x_{t-1}; ...; x_{t-q+1}]` in `R^{q*F}` so the first `F` rows represent the current cycle `t` (`m = W - q + 1 >= 3` delay states per 30-cycle window).
- **Local vs Global Modes:** `mode='local'` fits per-window Exact DMD independently in batched NumPy (`fit()` is a no-op). `mode='global'` pools consecutive pairs `(z_t, z_{t+1})` strictly within TRAIN-split engines (never across engine boundaries) via either `global_scope='pooled'` or `global_scope='per_dataset'`.
- **Dataset-Identity Assumption (`global_scope='per_dataset'`):** Validation tuning selected `per_dataset` (`FD001..FD004` each get a dedicated global operator), which assumes the subset/dataset identity (`FD001..FD004`) is known at inference time when routing a window to its corresponding operator.
- **Eigenvalue Growth & Stabilization:** Mild growth modes (`max|eig| ≈ 1.017` local, `1.021` global) reflect genuine accelerating degradation over 20 cycles; optional stabilization (`|lambda| <= 1.0`, default off) degraded validation RMSE in both modes (`0.0758 -> 0.0772` global; `0.0800 -> 0.0804` local).

## Reproducing Stage 3 Baselines & Evaluation Harness

```powershell
# Tune LinearTrend lookback k on val only, evaluate Persistence & LinearTrend across 5 val seeds,
# write results/baselines_val.csv, results/baselines_val_per_engine.csv, and plot RMSE vs horizon
.\.venv\Scripts\python.exe -m src.eval.run_baselines

# Run complete test suite (Stages 1-3)
.\.venv\Scripts\python.exe -m pytest -v
```

- **Unified Forecaster Contract (`src/models/base.py`):** Every model implements `fit(train_data, val_data)` (iterable/generator stream over windows), `predict(X) -> (N, max_horizon, F)`, `name`, `params`, and `n_trainable_params()`.
- **Engine-Equal Evaluation (`src/eval/`):** Errors are averaged per window within each engine (per sensor, then averaged over sensors) and weighted equally across engines (`1/E`). `split='test'` raises `PermissionError` unless `allow_test=True`. Original-scale `rmse_orig_scale` and `mae_orig_scale` use true target-cycle `regime_id` values strictly for reporting; regimes are never forecast.
- **Tuned `LinearTrend` Baseline (`configs/base.yaml`):** Sweeping `k ∈ {3, 5, 10, 15, 20, 30}` strictly on validation splits (`results/linear_trend_val_tuning.csv`) selected **`k = 30`** (`val_rmse_cum20 = 0.08441`, outperforming `Persistence` `0.1050`).

## Reproducing Stage 2 Artifacts

```powershell
# 1. Fit & verify operating regimes (k=6) strictly on TRAIN-split engines (seeds 0-4)
.\.venv\Scripts\python.exe -m src.data.regimes

# 2. Fit per-(seed, regime, sensor) min-max scalers & audit out-of-range val/test counts
.\.venv\Scripts\python.exe -m src.data.scaling

# 3. Compute regime-normalized common sensors across FD001-FD004 and seeds 0-4
.\.venv\Scripts\python.exe -m src.data.sensors

# 4. Generate lazy window counts summary (window_len=30, horizon=20, stride=1)
.\.venv\Scripts\python.exe -m src.data.windows

# 5. Run complete test suite
.\.venv\Scripts\python.exe -m pytest -v
```

## Lazy Windowing & Inverse Scaling Protocol

- `LazyWindowStore` (`src/data/windows.py`) retains only per-engine scaled `float32` trajectories in memory (**15.68 MB** across all 1,416 engines) and never writes materialized `X` or `Y` arrays to disk.
- `iter_arrays(...)` yields `(X_chunk, Y_chunk, target_regime_ids_chunk)` in configurable chunks (`get_arrays(...)` concatenates chunks on demand for small subsets/evaluation).
- **Important (`target_regime_ids`):** `target_regime_ids` of shape `(N, horizon)` holds the true observed operating regime of each target cycle and is used **strictly for inverse-transforming predictions and targets back to original physical sensor units** during error reporting. Operating regimes are **never** forecast.
- When `windowing.include_op_settings: true`, scaled `op_setting_1..3` are appended to `X` as extra input channels (`(N, 30, F+3)`) and are never included in `Y` (`(N, horizon, F)`).

## Decisions

1. **`data.use_truncated_for_forecasting` (`true` by default):** Including the `707` truncated `test_FD001..test_FD004` engines (`source = "test_truncated"`) expands usable forecasting trajectories from `100` to `1,416` engines (`196,590` usable `(30, 20)` windows). **Consequence:** truncated engines allocated into forecasting splits **can no longer be used for the future RUL evaluation extension without contamination**. Setting `data.use_truncated_for_forecasting: false` in `configs/base.yaml` restores the `train_full`-only protocol (`709` engines across `FD001..FD004`).
2. **No Imputation Beyond Last Observed Cycle (`observed` flag):** Truncated engines carry `life_total = last_observed_cycle + RUL` and `life_fraction = cycle / life_total` with `observed = True` strictly on recorded cycles. `LazyWindowStore` skips engines shorter than `window_len + horizon` (`54` short truncated engines with `< 50` cycles at `horizon=20`) and never produces a window extending past `last_observed_cycle`.
3. **Collision-Free Global `engine_uid`:** Uses `{dataset}_{train|test}_{engine_id}` to prevent collisions between `train_FD00X` and `test_FD00X` IDs across all `1,416` engines.
4. **FD004 Engine Count Discrepancy (`249 / 248` vs `248 / 249`):** NASA's bundled `readme.txt` transposes FD004's counts; actual files contain **249** train engines (`61,249` rows) and **248** test engines (`41,214` rows, `248` RUL lines). `configs/base.yaml` uses the verified counts.
5. **Canonical Operating-Regime Clustering (`src/data/regimes.py`):** `KMeans(k=6)` is fit strictly on TRAIN-split `op_setting_1..3` rows per seed and centroids are sorted lexicographically so `regime_id=0` consistently maps to `(0, 0, 100)` across all 5 seeds (`FD001` and `FD003` fall exclusively into `regime_id=0`; `FD002` and `FD004` span all 6 regimes with centroid separation `768x` intra-cluster radius).
6. **Per-(Regime, Sensor) Min-Max Scaling (`src/data/scaling.py`):** Fit strictly on TRAIN-split rows per seed; degenerate `(regime, sensor)` ranges (`raw_range < 1e-8`) use `scale = 1e-8` and are logged (`sensor_1, 5, 18, 19` in all 6 regimes; `sensor_16` in regimes `0, 3, 4, 5`). Values outside `[0, 1]` on val/test (`0.0024%–0.0148%`) are counted and never clipped. Global TRAIN min-max bounds for `op_setting_1..3` are also stored for optional `include_op_settings=true`.
7. **Common Sensor Selection (`configs/sensors_common.yaml`):** On regime-normalized TRAIN-split engines across all 4 subsets and 5 seeds, thresholding `trend >= 0.24` and `noise < 0.25` sits cleanly above all discrete/quantized non-degradation channels (`sensor_10` max `0.2363`, `sensor_6` max `0.2266`, `sensor_16` max `0.0981` with `noise = 0.535`). Across all 5 seeds `0–4`, the **default intersection** yields **12 sensors** (`2, 3, 4, 8, 9, 11, 13, 14, 15, 17, 20, 21`) and the **alternative union** yields **14 sensors** (adding `sensor_7, sensor_12`, matching the classic FD001 literature set). `sensor_7` and `sensor_12` fall just below `0.24` in `FD002` (`0.212`, `0.229`) because pooled `regime 0` min-max scaling mixes `FD001/FD003` fault ranges with `FD002`, inducing slight inter-regime offset shifts.
8. **Tier B (N-CMAPSS) Safety Check & Guardrails:** Official S3 archive returned `403` and legacy `N-CMAPSS.zip` returned `404`; `src/data/ncmapss.py` codifies `W + X_s` input guardrails (excluding `X_v` and `theta`) and per-flight `(mean, std)` cycle aggregation if local `.h5` files are provided later.
9. **Relative Configuration Paths & Seed Logging:** All paths resolve relative to repo root via `src.utils.config.resolve_path` and every stochastic step sets/logs seeds via `src.utils.seed.set_seed`.

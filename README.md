# Hankel-DMD vs LSTM for Multivariate Machine Degradation Forecasting

Complete empirical benchmark and early-warning prototype (Stages 1–8) comparing **Exact Hankel Dynamic Mode Decomposition (Hankel-DMD)** against **LSTM** and classical forecasting baselines on multivariate engine degradation trajectories from **NASA C-MAPSS** (`FD001`–`FD004`).

---

## 1. Project Summary

This repository asks a reproducible scientific question: *Under strictly identical causal inputs, engine-equal validation, and leak-free scaling/splits, how do linear delay-coordinate Koopman/DMD operators (local per-window and global TRAIN-pooled) compare with recurrent neural networks (LSTM) on multi-step multivariate degradation forecasting and downstream early-warning maintenance support?*

- **Forecasting formulation:** Given a causal `30`-cycle window (`12` regime-normalized common sensors), directly predict the next `20` cycles (`(N, 30, 12) -> (N, 20, 12)`).
- **Headline cross-condition metric:** `rmse_common` (physical RMSE divided per sensor by its pooled unified TRAIN standard deviation, engine-equal weighted), reported alongside `skill_vs_persistence = 1 - RMSE / RMSE_persistence` and paired `95%` engine-level bootstrap intervals (`B=2000`). Irreducible noise-floor excess error (`±10%` sensitivity bounds) is documented in Appendix tables (`reports/experiments_1_4.md`).
- **Scope notice:** The Stage 8 warning module is a **maintenance-support prototype strictly on simulated C-MAPSS data**, **NOT** a failure-date predictor or calibrated RUL estimator.

---

## 2. Dataset Sources, Provenance & License Notes

- **Dataset:** NASA Prognostics Center of Excellence — *Turbofan Engine Degradation Simulation Data Set* (**C-MAPSS**, `FD001`–`FD004`).
- **Official source downloaded:** NASA Open Data Portal legacy archive (`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`, resolved via `https://data-nasa-bucket-production.s3.us-east-1.amazonaws.com/legacy/CMAPSSData.zip`; SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`).
- **Provenance & usage terms:** Raw NASA PCoE files are US Government works made publicly available for research and educational use (`data/raw/SOURCE.md` records file byte counts, engine counts, and SHA-256 digests). Raw files stay gitignored and untouched.
- **FD004 count discrepancy resolved:** NASA's bundled `readme.txt` transposes FD004 counts (`248` train / `249` test); actual data files contain **249** `train_FD004` engines (`61,249` rows) and **248** `test_FD004` engines (`41,214` rows, `248` RUL lines).
- **Tier B (N-CMAPSS) skipped cleanly:** Official S3 / Open Data links returned HTTP `403`/`404` without verifiable pre-download sizes/checksums. `src/data/ncmapss.py` preserves strict `W + X_s` input guardrails (blocking hidden `X_v`/`theta`) if local `.h5` files are supplied later.

---

## 3. Repository Structure

```text
hankel-vs-lstm/
├── README.md
├── pyproject.toml                       # Pinned environment deps (numpy..pydmd, torch==2.14.1+cu130)
├── configs/
│   ├── base.yaml                        # Seeds, paths, C-MAPSS subsets, regimes, windowing, grids
│   ├── sensors_common.yaml              # Regime-normalized train-only 12-sensor default & 14-sensor union
│   ├── hankel_dmd_best.yaml             # Frozen Stage 4 tuned DMD hyperparams (pre-test-freeze)
│   ├── lstm_best.yaml                   # Frozen Stage 5 tuned LSTM hyperparams vs reference
│   ├── experiments.yaml                 # Stage 7A/7B experiment grids & protocols
│   ├── experiments_7c.yaml              # Stage 7C common-scale, validity gate & truncated repair config
│   ├── experiments_7d.yaml              # Stage 7D 15-seed small fractions, retuning & noise floor config
│   └── warning.yaml                     # Stage 8 causal PCA HI & VAL-calibrated warning thresholds
├── docs/
│   └── related_work_todo.md             # Prior work verification checklist (DMD/LSTM, PHM, C-MAPSS)
├── scripts/
│   ├── run_core_comparison.py           # Stage 6 frozen evaluation, Wilcoxon stats & plots
│   ├── time_dmd_tuning_seed0.py         # Seed 0 timed DMD & LinearTrend grid measurement
│   ├── run_experiments_1_4.ps1 / .sh    # Stage 7A/7D runner (--quick / --train_noise)
│   ├── run_experiments_5_8.ps1 / .sh    # Stage 7B/7C runner (--quick)
│   └── run_all.ps1 / .sh                # Full Stage 6 -> 7 -> 8 -> 8B runner (--quick supported)
├── experiments/
│   ├── common.py / eval_common.py       # Provenance, rmse_common, paired bootstrap, noise wrapper
│   ├── noise_floor.py                   # Train-only Savitzky-Golay 1-step noise floor estimator
│   ├── exp1_horizon.py .. exp8_ncmapss.py
│   └── build_summary_and_report.py / build_summary_and_report_5_8.py
├── src/
│   ├── data/                            # loader, unified, splits, regimes, scaling, sensors, windows, ncmapss
│   ├── models/                          # base, baselines, hankel_dmd, lstm
│   ├── eval/                            # metrics, aggregation, timing, harness, run_baselines/dmd/lstm
│   ├── warning/                         # health_indicator, thresholds, evaluate, matched_fa (Stage 8B)
│   └── utils/                           # config.py, seed.py
├── notebooks/
│   ├── 01_eda_fd001.ipynb
│   └── 02_eda_expanded.ipynb
├── results/                             # Tracked CSV tables with commit & config SHA-256 provenance
├── reports/
│   ├── core_comparison.md
│   ├── experiments_1_4.md
│   ├── experiments_5_8.md
│   ├── warning_module.md                # Stage 8B Matched-FA headline + Stage 8 Appendix A
│   └── figures/                         # All Stage 1-8B figures (PNG)
└── tests/                               # Full pytest verification suite (Stages 1-8B)
```

---

## 4. Environment & Reproduction Guide

Runs on Python 3.11 inside `.venv` (`pydmd==2025.8.1`, `torch==2.14.1+cu130` CUDA on `NVIDIA GeForce RTX 5050 Laptop GPU`).

```powershell
# 0. Setup virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .

# Stage 1-2: Unified ingestion, regimes (k=6), scalers, common sensors & window index
.\.venv\Scripts\python.exe -m src.data.unified
.\.venv\Scripts\python.exe -m src.data.splits
.\.venv\Scripts\python.exe -m src.data.regimes
.\.venv\Scripts\python.exe -m src.data.scaling
.\.venv\Scripts\python.exe -m src.data.sensors
.\.venv\Scripts\python.exe -m src.data.windows

# Stage 3-5: Baselines, Hankel-DMD, and LSTM tuning + VAL evaluation
.\.venv\Scripts\python.exe -m src.eval.run_baselines
.\.venv\Scripts\python.exe -m src.eval.run_dmd
.\.venv\Scripts\python.exe -m src.eval.run_lstm --mode tune
.\.venv\Scripts\python.exe -m src.eval.run_lstm --mode eval

# Full held-out TEST pipeline (Stage 6 Core + Stage 7 Experiments 1-8 + Stage 8/8B Warning):
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
# Fast end-to-end smoke check (seed 0, reduced grids):
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1 -Quick

# Stage 8B Matched False-Alarm evaluation & Seed 0 DMD grid timing:
.\.venv\Scripts\python.exe scripts/time_dmd_tuning_seed0.py
.\.venv\Scripts\python.exe -m src.warning.matched_fa

# Full verification test suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 5. Summary Results (Copied Verbatim From Saved CSVs & Reports)

### A. Stage 6 Core Held-Out Test Comparison (`seeds 0–4`, Unified `all` Cohort, `results/core_test_summary.csv` & `reports/experiments_1_4.md`)

Cross-dataset `rmse_common` + `skill_vs_persistence` (`Exp 1`) alongside Stage 6 `rmse` (normalized) and `rmse_orig_scale`:

| Model | `h=1` `rmse_common` | `h=20` `rmse_common` | `h=20` Skill vs Pers | `h=20` `rmse` (norm) | `h=20` `orig_scale` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | `0.0285 ± 0.0002` | `0.0325 ± 0.0003` | `0.0000` | `0.1092 ± 0.0009` | `2.5274 ± 0.0402` |
| LinearTrend (`k=30`) | `0.0215 ± 0.0001` | `0.0264 ± 0.0002` | `+0.1874` | `0.0926 ± 0.0008` | `2.0189 ± 0.0328` |
| Hankel-DMD (`local`, `q=10,r=3`) | `0.0217 ± 0.0001` | `0.0262 ± 0.0003` | `+0.1946` | `0.0850 ± 0.0008` | `2.0454 ± 0.0477` |
| Hankel-DMD (`global per_dataset`, `q=15,r=0.99,reg=1`) | `0.0207 ± 0.0001` | `0.0240 ± 0.0001` | `+0.2615` | `0.0786 ± 0.0006` | `1.9112 ± 0.0210` |
| LSTM (`hidden=128,lr=1e-3,drop=0.2`) | `0.0205 ± 0.0001` | `0.0219 ± 0.0002` | `+0.3260` | `0.0758 ± 0.0006` | `1.6852 ± 0.0263` |

- **Paired 95% Engine Bootstrap (`LSTM − Global DMD`, `B=2000`, `rmse_common`, `740` unique engines):** `h=1` `-0.00026 [-0.00028, -0.00023]` (`wins L/D=618/122`); `h=20` `-0.00211 [-0.00225, -0.00197]` (`wins L/D=687/53`, excluding zero on unified & all 4 subsets at `h=5,10,20`). Note Wilcoxon/bootstrap tests across shared-pool seeds treat seeds as correlated splits (`reports/core_comparison.md`).

### B. Compute Cost Summary (`Tuning + Fit + Predict / 1,000 Windows` + Device, `reports/warning_module.md` & `results/dmd_tuning_timing_summary.csv`)

| Model | Device | Params | 1-Seed Tuning Grid (s) | Full Multi-Seed Grid (s) | Single-Seed Fit (s) | Predict / 1k Win (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | CPU (NumPy) | `0` | `0.00` (none) | `0.00` | `0.0000` | `0.48` |
| LinearTrend (`k=30`) | CPU (NumPy) | `0` | `5.60` (`6` cfgs Seed 0) | `27.98` (`×5` est.) | `0.0000` | `3.82` |
| Hankel-DMD (`local`) | CPU (NumPy) | `0` | `121.25` (`48` cfgs Seed 0) | `606.23` (`×5` est.) | `0.0000` | `119.53` |
| Hankel-DMD (`global`) | CPU (NumPy) | `0` | `179.39` (`120` cfgs Seed 0, SVD `111.50s`) | `896.95` (`×5` est.) | `0.6778` | `34.68` |
| LSTM (`hidden=128`) | CUDA (`RTX 5050 Laptop GPU`) | `103,664` | `745.88` (`12` cfgs/seed avg) | `2237.65` (`3×12` measured) | `78.6107` | `14.47` |

*(No single fit/predict speed-up ratio is quoted without hardware device and grid tuning cost alongside.)*

### C. Key Empirical Findings (`Experiments 1–7`, `reports/experiments_1_4.md` & `reports/experiments_5_8.md`)

- **Exp 2 (Data Efficiency, `rmse_common`, `h=20`, `15` seeds for `5–25%`):**
  - Frozen LSTM vs Global DMD interval excludes zero from **`10%` (`~98` engines)**: `0.0234 ± 0.0003` vs `0.0243 ± 0.0004` (`diff = -0.00091 [-0.00103, -0.00080]`); at `5%` (`~52` engines) the frozen interval spans zero (`+0.00008 [-0.00012, +0.00028]`). With VAL-retuning (`5%` excluded zero: `-0.00037`), tuning cost scales from `20s–76s` (Global DMD CPU) and `106s–877s` (LSTM CUDA).
- **Exp 3 (Input Noise Robustness, `h=20`, `rmse_common`):**
  - Under `"train clean, test noisy"`, LSTM outperforms Global DMD at low noise (`σ <= 0.05`) but **reverses at `σ >= 0.10`**: at `σ=0.10`, Global DMD achieves `0.0270 ± 0.0002` vs LSTM `0.0276 ± 0.0003` (`+0.00064 [+0.00048, +0.00080]`); at `σ=0.20`, Global DMD `0.0334 ± 0.0004` vs LSTM `0.0387 ± 0.0016`. When **noise-trained (`σ_train = 0.05` or `0.10`)**, LSTM reclaims significant advantage at every tested `σ ∈ [0.00, 0.20]` (`0.0243` vs `0.0262` at `σ=0.10`).
- **Exp 4 (Degradation Stage, `full_run_only` Primary, `h=20`, `rmse_common`):**
  - LSTM leads DMD across all three life stages, with widening margin in late life (`>= 0.66`): `healthy 0.0209` vs `0.0226`; `early 0.0214` vs `0.0230`; `late 0.0247` vs `0.0287` (`-0.00388 [-0.00431, -0.00346]`).
- **Exp 5 & 6 (Regimes, Fault Modes & Transfer, `rmse_common`, `h=20`):**
  - Disabling regime-aware normalization on `FD002`/`FD004` degrades `rmse_common` `37×–44×` across all models. Under valid `source_scaled` cross-subset transfers (`<10%` OOR inputs), `fault_only` gaps average `1.16×` (LSTM) / `1.21×` (Global DMD), showing strong asymmetry (`FD003->FD001` `1.02×`/`1.01×` vs `FD001->FD003` `1.41×`/`1.63×`). Four single->multi-regime transfers fail `<10%` OOR validity (`77.5%–78.5%` OOR).
- **Exp 7 (Truncated-Engine Ablation, Shared Full-Run Scaler, `rmse_common`, `h=20`):**
  - Adding truncated engines improves `100%` LSTM by `-0.00053 [-0.00067, -0.00040]` (`-2.3%`, `5/5` seeds), while `Global DMD` shows near-zero change (`-0.00002 [-0.00008, +0.00004]`, spans zero). At matched ~`496`-engine counts, `100%` full-run LSTM beats `50%` mixed (`+0.00032` higher error for mixed), confirming full-run engines remain more informative per unit than truncated ones.

### D. Stage 8B Matched False-Alarm Maintenance Warning Prototype (`reports/warning_module.md`)

- **Causal PCA HI Selection (VAL only):** `per_dataset` PCA won in **5/5** seeds (`VAL unified Spearman = 0.7910`, quality score `0.7806` vs `pooled` `0.6999` / `0.5811`). `critical_threshold` (`25th` percentile final-cycle `train_full` TRAIN HI) ranged `0.5972–0.6294`.
- **Stage 8 Audit & Stage 8B Per-Model Calibration:** Stage 8 (`v0.1-experiments`) calibrated one shared `(warning_threshold, k)` per seed solely on VAL `lstm` causal-EMA forecasts (`2.8%–31.0%` unmatched test FA; moved to Appendix A of `reports/warning_module.md` as `"different operating points"`). Stage 8B calibrates `(warning_threshold, consecutive_k)` **per alarm source on VAL** for `alpha ∈ {0.02, 0.05, 0.10}`.
- **Headline Matched-FA Primary Cohort (`alpha = 0.05`, `source = train_full`, `392` unique engines, `results/warning_matched_test.csv`):**

| Alarm Source | VAL Thr / `k` | TEST Healthy FA `[95% CI]` | Eff. Lead Cycles `[95% CI]` | Lead Life Fraction `[95% CI]` | Missed Rate | Crit Lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_forecast_baseline` (Obs EMA) | `0.4450` / `1` | `7.1% [4.4, 9.2%]` | `58.8 [54.9, 61.8]` | `0.271 [0.251, 0.284]` | `0.2%` | `16.1` |
| `persistence_causal_ema_hi` | `0.4490` / `10` | `7.1% [4.4, 9.2%]` | `58.1 [54.3, 61.1]` | `0.268 [0.248, 0.282]` | `0.2%` | `16.2` |
| `hi_linear_extrapolation` | `0.5545` / `8` | `6.5% [4.0, 8.5%]` | `57.6 [54.0, 61.1]` | `0.266 [0.248, 0.280]` | `0.0%` | `39.0` |
| `persistence` (Stage 8 EMA) | `0.5315` / `5` | `8.2% [5.1, 10.2%]` | `59.6 [55.5, 62.7]` | `0.277 [0.257, 0.289]` | `0.0%` | `29.1` |
| `linear_trend` (Stage 8 EMA) | `0.4770` / `2` | `7.9% [5.2, 10.2%]` | `63.8 [60.1, 66.7]` | `0.296 [0.277, 0.309]` | `0.0%` | `26.1` |
| `hankel_dmd_local` (Stage 8 EMA) | `0.4490` / `2` | `8.2% [5.4, 10.6%]` | `63.3 [59.4, 66.7]` | `0.292 [0.271, 0.305]` | `0.0%` | `21.7` |
| `hankel_dmd_global_per_dataset` | `0.4680` / `1` | `7.3% [4.5, 9.4%]` | `65.3 [61.0, 68.2]` | `0.298 [0.277, 0.311]` | `0.0%` | `27.9` |
| `lstm` (Stage 8 EMA) | `0.4625` / `1` | `6.5% [3.7, 8.3%]` | `65.1 [61.3, 67.9]` | `0.299 [0.280, 0.310]` | `0.0%` | `27.9` |

- **Key Matched-FA Answers (`results/warning_matched_bootstrap_ci.csv`, `B=2000` engines, bounded by `H=20` lookahead):**
  - **vs `no_forecast_baseline`:** Multivariate `LSTM` (`+6.31 [+4.98, +7.69]` at `α=0.05`) and `Global DMD` (`+6.38 [+5.05, +7.79]` at `α=0.05`) consistently gain `+3.9` to `+7.4` cycles across `α ∈ {0.02, 0.05, 0.10}` with CIs excluding zero (note `persistence_causal_ema_hi` matches the baseline identically at `k_obs=1` and differs by `-0.57` to `-1.22` cycles overall when cross-time `k>1` lowers baseline threshold).
  - **vs `hi_linear_extrapolation`:** `LSTM` (`+10.60` / `+7.18` / `+5.34`) and `Global DMD` (`+7.17` / `+7.26` / `+3.16`) outperform extrapolating smoothed HI alone at all three `α` budgets (CIs exclude zero), while `local DMD` and `linear_trend` span zero at `α=0.10`.
  - **LSTM vs Global DMD:** Mixed across operating points — `LSTM` gains `+3.43 [+2.69, +4.15]` at `α=0.02` and `+2.18 [+1.30, +3.00]` at `α=0.10`, while at `α=0.05` the lead difference is indistinguishable from zero (`-0.08 [-0.81, +0.63]` cycles, with `-0.9%` lower test FA `[-2.0%, -0.0%]`).
- **Secondary Censored Set (`test_truncated`, `367` engines — NEVER mixed into primary, Stage 8 shared threshold):** Warned rates before censoring `31.8%` (`No-Forecast`), `40.7%` (`Local DMD`), `44.4%` (`Global DMD`), `44.0%` (`LSTM`), `61.8%` (`Persistence`).

---

## 6. Limitations

1. **All data are simulated:** NASA C-MAPSS represents numerical thermo-mechanical simulation trajectories rather than field telemetry; the Stage 8 warning module is a prototype decision-support aid, not a field failure-date predictor.
2. **5-seed variability (`15` seeds for Exp 2 small fractions):** Primary splits cover seeds `0–4` (`15` seeds only for `5%, 10%, 25%` fractions in Exp 2).
3. **Shared engines across seeds:** Unified seeds partition overlapping subsets of the same `1,416` C-MAPSS engines; cross-seed averages do not multiply effective independent sample size (engine-level bootstrap resamples over unique held-out engines).
4. **Frozen hyperparameters across transfer, truncation & noise experiments:** `pre-test-freeze` hyperparameters stay fixed across subsets, cross-domain transfer, noise injection, and truncated ablations (except the separately labeled Exp 2 `retuned` series).
5. **Pooled tuning protocol in earlier stages:** Stage 4/5 hyperparameters (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`) were tuned once on unified VAL before `pre-test-freeze`.
6. **Test-set reuse across Stages 6–8 & truncated RUL contamination:** Core comparison, Exp 1–7, and Stage 8 reuse the same held-out test engine partitions (with Stage 8 thresholds calibrated strictly on TRAIN+VAL before test evaluation). Truncated `test_FD00X` engines used in forecasting splits cannot be reused for an uncontaminated RUL study without re-splitting.
7. **Experiment 6 invalid transfer cells & Variant B sensitivity analysis:** Four `single->multi-regime` transfers fail the `<10%` out-of-range check (`~77.5%–78.5%` OOR) and are excluded from shift averages. Variant B (`target_train_normalized`) is strictly a **target-statistics renormalization sensitivity test**, not a domain-adaptation improvement over Variant A.
8. **Experiment 8 skipped:** Official N-CMAPSS downloads returned HTTP `403`/`404` and were skipped safely under disk/checksum rules.
9. **Stage definitions depend on total life:** `life_fraction = cycle / life_total` relies on observed failure length (`train_full`) or `last_observed_cycle + RUL_FD00X` (`test_truncated`), making truncated warning lead times right-censored.
10. **Uncertainty of the noise-floor estimate:** The Savitzky-Golay (`w=7, polyorder=1`) 1-step floor carries approximation error in rapid-curvature regions; excess-error tables appear strictly in Appendix A with a `±10%` floor sensitivity range.
11. **MAPE near-zero instability & regime/dataset-ID assumption:** Min-max normalized signals trigger `mape_eps = 0.05` denominator exclusions; multi-condition scaling, `global_scope='per_dataset'` DMD routing, and **per-dataset PCA HI** assume operating regimes (`op_setting_1..3`) and **dataset identity (`FD001..FD004`) are known at inference time**.
12. **Lead time depends on HI definition & early-warning utility saturation:** Lead-time magnitudes (`cycles` and `life_fraction`) depend directly on the HI formulation (`per_dataset` PC1 weights, `[0,1]` train normalization, causal EMA `alpha=0.25`) and VAL calibration criteria; **warnings triggered far earlier than an actionable maintenance window are not necessarily operationally beneficial** if they invite premature inspection or threshold erosion.
13. **Stage 8B regenerated files & observed pipeline runtimes:** Stage 8B regenerated `reports/warning_module.md` (with Stage 8 shared-threshold preserved as Appendix A) alongside new CSVs (`results/warning_matched_*.csv`, `results/dmd_tuning_seed0_timed.csv`, `results/dmd_tuning_timing_summary.csv`; per-engine `7.5 MB` CSV gitignored) and figures (`reports/figures/warning_matched_tradeoff_curves.png`, `warning_matched_alpha_comparison.png`), keeping `results/warning_*.csv` and Stage 8 PNGs intact. Observed heavy runtimes: Stage 8B 5-seed matched-FA `~3.2m` (`191.68s`), Seed-0 DMD + baseline grid timing `~5.2m` (`314s`; 5-seed DMD grids `~25m` est. CPU), and LSTM 3-seed grid tuning `37.3m` (`2237.65s` CUDA); full scratch pipeline execution spans ~1–2 hours depending on retuning sweeps (`scripts/run_all.ps1 -Quick` runs Seed 0 smoke verification in minutes).

---

## 7. Key Decisions Log

1. **`data.use_truncated_for_forecasting: true` (Stage 1B):** Expands usable dataset from `100` to `1,416` engines (`196,590` `(30,20)` windows). Truncated engines carry `observed=True` strictly on recorded cycles with zero imputation and never enter Stage 8 primary failure-observed warning metrics.
2. **Collision-free `engine_uid` & resolved FD004 counts (`Stage 1B`):** Uses `{dataset}_{train|test}_{engine_id}` across `1,416` engines and verified `249` train / `248` test FD004 engines.
3. **Train-only `KMeans (k=6)` regimes & per-(regime, sensor) min-max scaling (`Stage 2`):** Lexicographically sorted centroids guarantee `regime_id=0` matches sea-level (`FD001`/`FD003`); degenerate constant channels (`1, 5, 18, 19`, plus `16` in 4 regimes) use `scale=1e-8`; val/test outputs stay unclipped.
4. **Regime-normalized `12`-sensor default set (`Stage 2`, `configs/sensors_common.yaml`):** Intersection across all `4` subsets and `5` seeds (`trend >= 0.24`, `noise < 0.25`) selects `2, 3, 4, 8, 9, 11, 13, 14, 15, 17, 20, 21` (alternative union keeps `14` adding `7, 12`).
5. **Lazy float32 windowing (`Stage 2`, `src/data/windows.py`):** Holds per-engine trajectories in `~15.68 MB` and never materializes full `X/Y` arrays to disk; `target_regime_ids` inverse-scales targets/predictions only for physical reporting (`regimes` are never forecast).
6. **Stacking, stability & VAL selections (`Stages 3–5`):** Latest-first Hankel stacking `z_t = [x_t; ...; x_{t-q+1}]`; eigenvalue stabilization left off per Stage 4 VAL ablation; `LSTM` keeps `stride_train=1` on RTX 5050 CUDA (`~2.28s/epoch`); `pre-test-freeze` tag locked hyperparameters prior to Stage 6.
7. **Common scale `rmse_common` & Stage 8 VAL calibration (`Stages 7C–8`):** Standardized cross-dataset comparisons using pooled TRAIN sensor stds; fixed `configs/warning.yaml` prior to test evaluation; selected `per_dataset` causal PCA HI (`alpha=0.25`) and `(warning_threshold, k)` strictly on VAL.

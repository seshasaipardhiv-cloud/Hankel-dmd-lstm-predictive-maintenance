# Warning Module Report — Stage 8B Matched False-Alarm Comparison (Headline)

- **Git Commit:** `e24f32fe0b5247de8a71f409a1de4f0cd1819c6a`
- **Config Hash (`configs/warning.yaml`):** `c9d8ee566d8604eae2af16605f90dfefe0a7dea5fa80b7f3d6476625604c3a2a`
- **Prototype Disclaimer:** Maintenance-support evaluation on simulated C-MAPSS data ONLY; **not a failure-date predictor**. Calibration (`warning_threshold`, `k`) uses **VAL engines strictly**; TEST healthy false alarms differ naturally from VAL α targets due to split sampling variance.
- **Horizon Bound Note:** Forecasting horizon $H = 20$ cycles upper-bounds the pure forward-look lead gain any 20-step predictor can theoretically add over a zero-lag current-HI baseline (`<= 20` cycles unless noise/smoothing shifts operating thresholds).

## 1. Audit of Stage 8 Threshold Calibration

- **Finding:** Stage 8 calibrated **ONE shared `(warning_threshold, consecutive_k)` per seed** strictly on VAL `lstm` **causal-EMA-smoothed forecasted HI** (`alpha=0.25`, initialized at current `obs_hi_smooth[t]`). All 5 Stage 8 models (`no_forecast_baseline` evaluated on `obs_hi_smooth`, and `persistence`, `hankel_dmd_local`, `hankel_dmd_global_per_dataset`, `lstm` evaluated on `causal_ema_forecast`) shared that identical seed threshold — so they operated at **unmatched** test healthy FA rates (`2.8%` baseline, `6.2%` LSTM, `8.2%` Global DMD, `31.0%` Persistence).
- **Why Stage 8 `persistence` hit 31% FA despite `causal_ema_forecast`:** `PersistenceForecaster` repeats the unsmoothed noisy last sensor cycle `raw_hi_obs[t]`, causing `causal_ema` to climb toward single-cycle spikes over 20 steps. Persisting the baseline's smoothed `obs_hi_smooth[t]` (`persistence_causal_ema_hi`) removes that artifact cleanly.
```text
 seed                         model                        calibrated_on     evaluated_on_hi  warning_threshold  consecutive_k
    0          no_forecast_baseline lstm_forecast_hi_causal_ema (shared)      obs_causal_ema              0.465              2
    0                   persistence lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.465              2
    0              hankel_dmd_local lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.465              2
    0 hankel_dmd_global_per_dataset lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.465              2
    0                          lstm lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.465              2
    1          no_forecast_baseline lstm_forecast_hi_causal_ema (shared)      obs_causal_ema              0.455              3
    1                   persistence lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.455              3
    1              hankel_dmd_local lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.455              3
    1 hankel_dmd_global_per_dataset lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.455              3
    1                          lstm lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.455              3
    2          no_forecast_baseline lstm_forecast_hi_causal_ema (shared)      obs_causal_ema              0.460              2
    2                   persistence lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    2              hankel_dmd_local lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    2 hankel_dmd_global_per_dataset lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    2                          lstm lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    3          no_forecast_baseline lstm_forecast_hi_causal_ema (shared)      obs_causal_ema              0.460              3
    3                   persistence lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              3
    3              hankel_dmd_local lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              3
    3 hankel_dmd_global_per_dataset lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              3
    3                          lstm lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              3
    4          no_forecast_baseline lstm_forecast_hi_causal_ema (shared)      obs_causal_ema              0.460              2
    4                   persistence lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    4              hankel_dmd_local lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    4 hankel_dmd_global_per_dataset lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
    4                          lstm lstm_forecast_hi_causal_ema (shared) forecast_causal_ema              0.460              2
```

## 2. Headline Results: Per-Model VAL Calibration at Matched α ∈ {0.02, 0.05, 0.10}

### Summary Across Primary Full-Run Test Engines (`unified`, 5 Seeds, 95% Engine Bootstrap CIs)
```text
 alpha                      source_model  warning_threshold_mean  consecutive_k_mode  val_fa%        test_fa_ci95     eff_lead_ci95         lead_lf_ci95      missed_ci95    crit_lead_ci95
  0.02              no_forecast_baseline                  0.4620                   1     1.91    3.7% [1.7, 5.1%] 50.6 [47.4, 53.3] 0.233 [0.216, 0.245] 0.9% [0.1, 1.6%] 15.8 [14.6, 16.9]
  0.02         persistence_causal_ema_hi                  0.4670                  10     1.91    3.6% [1.5, 5.0%] 50.0 [46.8, 52.7] 0.230 [0.214, 0.242] 0.6% [0.0, 1.0%] 16.2 [15.0, 17.3]
  0.02           hi_linear_extrapolation                  0.5625                  10     1.91    3.9% [1.7, 5.2%] 47.3 [44.2, 50.0] 0.218 [0.203, 0.229] 0.9% [0.1, 1.6%] 31.7 [29.8, 33.2]
  0.02                       persistence                  0.5485                   8     1.91    4.3% [2.0, 5.5%] 51.3 [47.8, 53.7] 0.238 [0.220, 0.248] 0.0% [0.0, 0.0%] 28.7 [26.7, 29.9]
  0.02                      linear_trend                  0.4985                   1     1.91    3.6% [1.5, 4.7%] 55.4 [52.2, 57.7] 0.255 [0.239, 0.266] 0.0% [0.0, 0.0%] 25.9 [24.2, 27.1]
  0.02                  hankel_dmd_local                  0.4700                   1     1.91    4.5% [2.0, 6.0%] 55.9 [52.8, 58.7] 0.257 [0.241, 0.268] 0.0% [0.0, 0.0%] 22.5 [20.7, 23.4]
  0.02     hankel_dmd_global_per_dataset                  0.4955                   1     1.91    3.2% [1.3, 4.3%] 54.7 [51.1, 57.1] 0.248 [0.231, 0.258] 0.7% [0.1, 1.5%] 27.9 [25.7, 29.2]
  0.02                              lstm                  0.4805                   1     1.91    3.6% [1.4, 4.5%] 58.2 [54.9, 60.4] 0.267 [0.250, 0.275] 0.0% [0.0, 0.0%] 28.2 [25.9, 29.2]
  0.02                   persistence_raw                  0.5520                  10     1.72    4.1% [1.9, 5.2%] 50.9 [47.3, 53.3] 0.236 [0.218, 0.246] 0.0% [0.0, 0.0%] 29.3 [27.2, 30.4]
  0.02                  linear_trend_raw                  0.5035                   1     1.91    3.7% [1.5, 4.8%] 55.7 [52.4, 58.0] 0.257 [0.241, 0.268] 0.0% [0.0, 0.0%] 27.0 [25.2, 28.1]
  0.02              hankel_dmd_local_raw                  0.4700                   2     1.81    4.5% [2.2, 6.0%] 57.0 [53.6, 59.6] 0.262 [0.244, 0.272] 0.0% [0.0, 0.0%] 22.8 [21.1, 23.9]
  0.02 hankel_dmd_global_per_dataset_raw                  0.5010                   1     1.81    3.6% [1.7, 5.0%] 55.5 [51.9, 58.0] 0.251 [0.234, 0.262] 0.7% [0.1, 1.5%] 30.0 [27.6, 31.3]
  0.02                          lstm_raw                  0.4855                   1     1.91    3.7% [1.4, 4.7%] 59.9 [56.5, 62.1] 0.274 [0.258, 0.283] 0.0% [0.0, 0.0%] 30.3 [28.2, 31.3]
  0.05              no_forecast_baseline                  0.4450                   1     4.77    7.1% [4.4, 9.2%] 58.8 [54.9, 61.8] 0.271 [0.251, 0.284] 0.2% [0.0, 0.5%] 16.1 [14.9, 17.3]
  0.05         persistence_causal_ema_hi                  0.4490                  10     4.58    7.1% [4.4, 9.2%] 58.1 [54.3, 61.1] 0.268 [0.248, 0.282] 0.2% [0.0, 0.5%] 16.2 [15.0, 17.3]
  0.05           hi_linear_extrapolation                  0.5545                   8     4.77    6.5% [4.0, 8.5%] 57.6 [54.0, 61.1] 0.266 [0.248, 0.280] 0.0% [0.0, 0.0%] 39.0 [36.0, 41.1]
  0.05                       persistence                  0.5315                   5     4.77   8.2% [5.1, 10.2%] 59.6 [55.5, 62.7] 0.277 [0.257, 0.289] 0.0% [0.0, 0.0%] 29.1 [27.1, 30.3]
  0.05                      linear_trend                  0.4770                   2     4.77   7.9% [5.2, 10.2%] 63.8 [60.1, 66.7] 0.296 [0.277, 0.309] 0.0% [0.0, 0.0%] 26.1 [24.2, 27.0]
  0.05                  hankel_dmd_local                  0.4490                   2     4.68   8.2% [5.4, 10.6%] 63.3 [59.4, 66.7] 0.292 [0.271, 0.305] 0.0% [0.0, 0.0%] 21.7 [20.0, 22.7]
  0.05     hankel_dmd_global_per_dataset                  0.4680                   1     4.77    7.3% [4.5, 9.4%] 65.3 [61.0, 68.2] 0.298 [0.277, 0.311] 0.0% [0.0, 0.0%] 27.9 [25.7, 29.2]
  0.05                              lstm                  0.4625                   1     4.48    6.5% [3.7, 8.3%] 65.1 [61.3, 67.9] 0.299 [0.280, 0.310] 0.0% [0.0, 0.0%] 27.9 [25.5, 28.8]
  0.05                   persistence_raw                  0.5335                  10     4.48    7.9% [4.8, 9.8%] 59.1 [55.1, 62.2] 0.275 [0.255, 0.287] 0.0% [0.0, 0.0%] 29.3 [27.2, 30.4]
  0.05                  linear_trend_raw                  0.4805                   3     4.77   7.7% [4.9, 10.0%] 64.0 [60.4, 67.0] 0.297 [0.278, 0.309] 0.0% [0.0, 0.0%] 27.0 [25.3, 28.0]
  0.05              hankel_dmd_local_raw                  0.4575                   2     4.68   8.8% [6.0, 11.4%] 63.7 [59.9, 67.0] 0.294 [0.274, 0.307] 0.0% [0.0, 0.0%] 23.5 [21.7, 24.4]
  0.05 hankel_dmd_global_per_dataset_raw                  0.4710                   2     4.77    7.5% [4.5, 9.6%] 65.2 [61.0, 68.1] 0.297 [0.277, 0.310] 0.2% [0.0, 0.8%] 29.3 [26.9, 30.6]
  0.05                          lstm_raw                  0.4695                   1     4.48    6.4% [3.5, 8.0%] 65.6 [62.0, 68.3] 0.301 [0.282, 0.312] 0.0% [0.0, 0.0%] 30.6 [28.3, 31.7]
  0.10              no_forecast_baseline                  0.4155                   2     9.54  12.7% [9.4, 15.7%] 69.2 [64.7, 73.0] 0.320 [0.296, 0.336] 0.0% [0.0, 0.0%] 15.4 [14.3, 16.7]
  0.10         persistence_causal_ema_hi                  0.4285                  10     9.16  11.8% [8.4, 14.6%] 68.1 [63.6, 71.6] 0.315 [0.292, 0.330] 0.0% [0.0, 0.0%] 16.2 [15.0, 17.3]
  0.10           hi_linear_extrapolation                  0.5120                   8     9.64  11.0% [7.4, 13.4%] 71.1 [66.8, 74.7] 0.329 [0.307, 0.343] 0.0% [0.0, 0.0%] 34.8 [32.6, 36.9]
  0.10                       persistence                  0.5110                   5     9.73  11.6% [7.9, 13.9%] 68.7 [63.9, 72.0] 0.318 [0.294, 0.330] 0.0% [0.0, 0.0%] 28.6 [26.8, 29.8]
  0.10                      linear_trend                  0.4590                   1     9.64  12.5% [8.8, 15.1%] 73.6 [69.3, 76.9] 0.341 [0.319, 0.353] 0.0% [0.0, 0.0%] 27.0 [25.1, 28.0]
  0.10                  hankel_dmd_local                  0.4280                   3     9.64 13.6% [10.5, 17.1%] 72.5 [68.1, 77.0] 0.334 [0.312, 0.350] 0.0% [0.0, 0.0%] 21.4 [19.8, 22.4]
  0.10     hankel_dmd_global_per_dataset                  0.4435                   1     9.35  11.8% [8.5, 14.7%] 74.2 [69.9, 78.0] 0.341 [0.318, 0.356] 0.0% [0.0, 0.0%] 27.2 [25.1, 28.5]
  0.10                              lstm                  0.4305                   2     9.64  11.8% [8.4, 14.7%] 76.3 [72.2, 79.8] 0.351 [0.329, 0.366] 0.0% [0.0, 0.0%] 27.6 [25.4, 28.5]
  0.10                   persistence_raw                  0.5145                  10     9.25  11.2% [7.4, 13.2%] 67.2 [62.7, 70.3] 0.312 [0.289, 0.324] 0.0% [0.0, 0.0%] 29.3 [27.2, 30.4]
  0.10                  linear_trend_raw                  0.4625                   2     9.54  12.5% [8.8, 15.1%] 74.2 [69.9, 77.4] 0.343 [0.321, 0.355] 0.0% [0.0, 0.0%] 28.1 [26.2, 29.1]
  0.10              hankel_dmd_local_raw                  0.4340                   2     9.73 13.8% [10.7, 17.5%] 73.4 [69.2, 77.7] 0.338 [0.316, 0.353] 0.0% [0.0, 0.0%] 23.2 [21.5, 24.8]
  0.10 hankel_dmd_global_per_dataset_raw                  0.4490                   1     9.64  12.7% [9.6, 15.8%] 75.8 [71.5, 79.8] 0.348 [0.326, 0.365] 0.0% [0.0, 0.0%] 30.0 [27.5, 31.2]
  0.10                          lstm_raw                  0.4345                   2     9.45  11.6% [8.4, 14.7%] 77.1 [73.1, 80.7] 0.355 [0.334, 0.370] 0.0% [0.0, 0.0%] 29.3 [27.1, 30.4]
```

### Per-Model VAL Calibration Summary (`results/warning_matched_thresholds.csv`)
```text
 alpha                      source_model  warning_threshold  consecutive_k  val_engine_fa_rate  val_missed_warning_rate
  0.02     hankel_dmd_global_per_dataset             0.4955            1.0              0.0191                   0.0094
  0.02 hankel_dmd_global_per_dataset_raw             0.5010            1.0              0.0181                   0.0094
  0.02                  hankel_dmd_local             0.4700            1.0              0.0191                   0.0019
  0.02              hankel_dmd_local_raw             0.4700            2.0              0.0181                   0.0019
  0.02           hi_linear_extrapolation             0.5625           10.0              0.0191                   0.0057
  0.02                      linear_trend             0.4985            1.0              0.0191                   0.0019
  0.02                  linear_trend_raw             0.5035            1.0              0.0191                   0.0019
  0.02                              lstm             0.4805            1.0              0.0191                   0.0000
  0.02                          lstm_raw             0.4855            1.0              0.0191                   0.0000
  0.02              no_forecast_baseline             0.4620            1.0              0.0191                   0.0113
  0.02                       persistence             0.5485            8.0              0.0191                   0.0000
  0.02         persistence_causal_ema_hi             0.4670           10.0              0.0191                   0.0113
  0.02                   persistence_raw             0.5520           10.0              0.0172                   0.0000
  0.05     hankel_dmd_global_per_dataset             0.4680            1.0              0.0477                   0.0000
  0.05 hankel_dmd_global_per_dataset_raw             0.4710            2.0              0.0477                   0.0000
  0.05                  hankel_dmd_local             0.4490            2.0              0.0468                   0.0000
  0.05              hankel_dmd_local_raw             0.4575            2.0              0.0468                   0.0000
  0.05           hi_linear_extrapolation             0.5545            8.0              0.0477                   0.0019
  0.05                      linear_trend             0.4770            2.0              0.0477                   0.0000
  0.05                  linear_trend_raw             0.4805            3.0              0.0477                   0.0000
  0.05                              lstm             0.4625            1.0              0.0448                   0.0000
  0.05                          lstm_raw             0.4695            1.0              0.0448                   0.0000
  0.05              no_forecast_baseline             0.4450            1.0              0.0477                   0.0038
  0.05                       persistence             0.5315            5.0              0.0477                   0.0000
  0.05         persistence_causal_ema_hi             0.4490           10.0              0.0458                   0.0038
  0.05                   persistence_raw             0.5335           10.0              0.0448                   0.0000
  0.10     hankel_dmd_global_per_dataset             0.4435            1.0              0.0935                   0.0000
  0.10 hankel_dmd_global_per_dataset_raw             0.4490            1.0              0.0964                   0.0000
  0.10                  hankel_dmd_local             0.4280            3.0              0.0964                   0.0000
  0.10              hankel_dmd_local_raw             0.4340            2.0              0.0973                   0.0000
  0.10           hi_linear_extrapolation             0.5120            8.0              0.0964                   0.0000
  0.10                      linear_trend             0.4590            1.0              0.0964                   0.0000
  0.10                  linear_trend_raw             0.4625            2.0              0.0954                   0.0000
  0.10                              lstm             0.4305            2.0              0.0964                   0.0000
  0.10                          lstm_raw             0.4345            2.0              0.0945                   0.0000
  0.10              no_forecast_baseline             0.4155            2.0              0.0954                   0.0019
  0.10                       persistence             0.5110            5.0              0.0973                   0.0000
  0.10         persistence_causal_ema_hi             0.4285           10.0              0.0916                   0.0019
  0.10                   persistence_raw             0.5145           10.0              0.0925                   0.0000
```

### Regime-Group Breakdown at Headline Target α = 0.05
```text
        group                  source_model        test_fa_ci95     eff_lead_ci95
single_regime          no_forecast_baseline  10.0% [4.2, 15.0%] 67.5 [61.1, 73.1]
single_regime     persistence_causal_ema_hi  10.0% [4.2, 15.0%] 66.4 [60.1, 72.1]
single_regime       hi_linear_extrapolation    4.0% [0.9, 6.5%] 55.3 [50.5, 59.1]
single_regime                   persistence    5.3% [0.9, 7.5%] 54.4 [48.6, 58.3]
single_regime                  linear_trend   9.3% [4.7, 15.0%] 70.7 [64.9, 75.3]
single_regime              hankel_dmd_local  11.3% [5.1, 16.7%] 70.0 [63.3, 75.3]
single_regime hankel_dmd_global_per_dataset 18.0% [11.2, 25.9%] 81.0 [74.0, 87.8]
single_regime                          lstm  16.0% [9.0, 23.1%] 80.6 [74.1, 86.7]
 multi_regime          no_forecast_baseline    6.0% [3.2, 8.4%] 55.4 [50.7, 59.5]
 multi_regime     persistence_causal_ema_hi    6.0% [3.2, 8.4%] 54.9 [50.1, 58.8]
 multi_regime       hi_linear_extrapolation   7.5% [4.0, 10.0%] 58.5 [53.7, 63.0]
 multi_regime                   persistence   9.4% [5.6, 12.2%] 61.6 [56.5, 65.7]
 multi_regime                  linear_trend    7.3% [4.0, 9.7%] 61.1 [56.9, 65.2]
 multi_regime              hankel_dmd_local   7.0% [4.4, 10.0%] 60.7 [56.2, 65.3]
 multi_regime hankel_dmd_global_per_dataset    3.1% [1.0, 4.6%] 59.2 [54.3, 62.8]
 multi_regime                          lstm    2.9% [0.7, 4.0%] 59.1 [55.0, 62.5]
```

## 3. Paired 95% Bootstrap Contrasts (`Unified`, B=2000 Unique Engines)

```text
 alpha                                                  comparison                  metric                            diff_ci95  n_lhs_gt_rhs  n_lhs_lt_rhs  n_ties
  0.02        persistence_causal_ema_hi_minus_no_forecast_baseline     effective_lead_time    -0.572 [-0.935, -0.251] (CI != 0)            71            69     252
  0.02        persistence_causal_ema_hi_minus_no_forecast_baseline lead_time_life_fraction    -0.003 [-0.005, -0.001] (CI != 0)            71            69     252
  0.02        persistence_causal_ema_hi_minus_no_forecast_baseline      engine_false_alarm -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.02        persistence_causal_ema_hi_minus_no_forecast_baseline          missed_warning -0.004 [-0.010, +0.000] (CI spans 0)             0             2     390
  0.02     persistence_causal_ema_hi_minus_hi_linear_extrapolation     effective_lead_time    +2.676 [+0.851, +4.405] (CI != 0)           260            95      37
  0.02     persistence_causal_ema_hi_minus_hi_linear_extrapolation lead_time_life_fraction    +0.012 [+0.003, +0.020] (CI != 0)           260            95      37
  0.02     persistence_causal_ema_hi_minus_hi_linear_extrapolation      engine_false_alarm -0.003 [-0.017, +0.011] (CI spans 0)             5             6     381
  0.02     persistence_causal_ema_hi_minus_hi_linear_extrapolation          missed_warning -0.004 [-0.010, +0.000] (CI spans 0)             0             2     390
  0.02          hi_linear_extrapolation_minus_no_forecast_baseline     effective_lead_time    -3.248 [-5.056, -1.394] (CI != 0)            95           252      45
  0.02          hi_linear_extrapolation_minus_no_forecast_baseline lead_time_life_fraction    -0.014 [-0.023, -0.006] (CI != 0)            95           252      45
  0.02          hi_linear_extrapolation_minus_no_forecast_baseline      engine_false_alarm +0.002 [-0.012, +0.015] (CI spans 0)             6             6     380
  0.02          hi_linear_extrapolation_minus_no_forecast_baseline          missed_warning +0.000 [-0.008, +0.008] (CI spans 0)             1             1     390
  0.02                      persistence_minus_no_forecast_baseline     effective_lead_time +0.384 [-1.312, +2.101] (CI spans 0)           181           181      30
  0.02                      persistence_minus_no_forecast_baseline lead_time_life_fraction +0.004 [-0.005, +0.012] (CI spans 0)           181           181      30
  0.02                      persistence_minus_no_forecast_baseline      engine_false_alarm +0.004 [-0.011, +0.020] (CI spans 0)             8             6     378
  0.02                      persistence_minus_no_forecast_baseline          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02                   persistence_minus_hi_linear_extrapolation     effective_lead_time    +3.632 [+1.652, +5.574] (CI != 0)           235           125      32
  0.02                   persistence_minus_hi_linear_extrapolation lead_time_life_fraction    +0.018 [+0.009, +0.027] (CI != 0)           235           125      32
  0.02                   persistence_minus_hi_linear_extrapolation      engine_false_alarm +0.002 [-0.017, +0.021] (CI spans 0)            12             9     371
  0.02                   persistence_minus_hi_linear_extrapolation          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02                     linear_trend_minus_no_forecast_baseline     effective_lead_time    +4.679 [+3.490, +5.982] (CI != 0)           271            84      37
  0.02                     linear_trend_minus_no_forecast_baseline lead_time_life_fraction    +0.022 [+0.016, +0.028] (CI != 0)           271            84      37
  0.02                     linear_trend_minus_no_forecast_baseline      engine_false_alarm -0.003 [-0.014, +0.009] (CI spans 0)             3             4     385
  0.02                     linear_trend_minus_no_forecast_baseline          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02                  linear_trend_minus_hi_linear_extrapolation     effective_lead_time    +7.927 [+5.967, +9.746] (CI != 0)           301            66      25
  0.02                  linear_trend_minus_hi_linear_extrapolation lead_time_life_fraction    +0.036 [+0.028, +0.044] (CI != 0)           301            66      25
  0.02                  linear_trend_minus_hi_linear_extrapolation      engine_false_alarm -0.004 [-0.018, +0.011] (CI spans 0)             5             7     380
  0.02                  linear_trend_minus_hi_linear_extrapolation          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02                 hankel_dmd_local_minus_no_forecast_baseline     effective_lead_time    +5.470 [+4.166, +6.757] (CI != 0)           279            71      42
  0.02                 hankel_dmd_local_minus_no_forecast_baseline lead_time_life_fraction    +0.024 [+0.019, +0.031] (CI != 0)           279            71      42
  0.02                 hankel_dmd_local_minus_no_forecast_baseline      engine_false_alarm +0.008 [-0.008, +0.023] (CI spans 0)             7             4     381
  0.02                 hankel_dmd_local_minus_no_forecast_baseline          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02              hankel_dmd_local_minus_hi_linear_extrapolation     effective_lead_time   +8.718 [+6.740, +10.796] (CI != 0)           294            67      31
  0.02              hankel_dmd_local_minus_hi_linear_extrapolation lead_time_life_fraction    +0.039 [+0.030, +0.048] (CI != 0)           294            67      31
  0.02              hankel_dmd_local_minus_hi_linear_extrapolation      engine_false_alarm +0.006 [-0.011, +0.023] (CI spans 0)             8             6     378
  0.02              hankel_dmd_local_minus_hi_linear_extrapolation          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02    hankel_dmd_global_per_dataset_minus_no_forecast_baseline     effective_lead_time    +3.925 [+2.512, +5.326] (CI != 0)           294            83      15
  0.02    hankel_dmd_global_per_dataset_minus_no_forecast_baseline lead_time_life_fraction    +0.015 [+0.008, +0.021] (CI != 0)           294            83      15
  0.02    hankel_dmd_global_per_dataset_minus_no_forecast_baseline      engine_false_alarm -0.005 [-0.019, +0.010] (CI spans 0)             4             8     380
  0.02    hankel_dmd_global_per_dataset_minus_no_forecast_baseline          missed_warning +0.000 [-0.010, +0.011] (CI spans 0)             3             3     386
  0.02 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation     effective_lead_time    +7.173 [+4.834, +9.534] (CI != 0)           285            98       9
  0.02 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation lead_time_life_fraction    +0.029 [+0.018, +0.040] (CI != 0)           285            98       9
  0.02 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation      engine_false_alarm -0.007 [-0.026, +0.013] (CI spans 0)             8            11     373
  0.02 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation          missed_warning +0.000 [-0.010, +0.011] (CI spans 0)             3             3     386
  0.02                             lstm_minus_no_forecast_baseline     effective_lead_time    +7.353 [+5.978, +8.703] (CI != 0)           327            57       8
  0.02                             lstm_minus_no_forecast_baseline lead_time_life_fraction    +0.033 [+0.026, +0.039] (CI != 0)           327            57       8
  0.02                             lstm_minus_no_forecast_baseline      engine_false_alarm -0.004 [-0.019, +0.011] (CI spans 0)             5             7     380
  0.02                             lstm_minus_no_forecast_baseline          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02                          lstm_minus_hi_linear_extrapolation     effective_lead_time  +10.601 [+8.285, +12.825] (CI != 0)           316            72       4
  0.02                          lstm_minus_hi_linear_extrapolation lead_time_life_fraction    +0.047 [+0.036, +0.057] (CI != 0)           316            72       4
  0.02                          lstm_minus_hi_linear_extrapolation      engine_false_alarm -0.006 [-0.025, +0.014] (CI spans 0)             8            11     373
  0.02                          lstm_minus_hi_linear_extrapolation          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.02                    lstm_minus_hankel_dmd_global_per_dataset     effective_lead_time    +3.427 [+2.686, +4.154] (CI != 0)           291            71      30
  0.02                    lstm_minus_hankel_dmd_global_per_dataset lead_time_life_fraction    +0.018 [+0.014, +0.021] (CI != 0)           291            71      30
  0.02                    lstm_minus_hankel_dmd_global_per_dataset      engine_false_alarm +0.001 [-0.009, +0.011] (CI spans 0)             3             2     387
  0.02                    lstm_minus_hankel_dmd_global_per_dataset          missed_warning    -0.007 [-0.016, -0.001] (CI != 0)             0             4     388
  0.05        persistence_causal_ema_hi_minus_no_forecast_baseline     effective_lead_time    -0.654 [-0.912, -0.426] (CI != 0)            18            67     307
  0.05        persistence_causal_ema_hi_minus_no_forecast_baseline lead_time_life_fraction    -0.003 [-0.004, -0.002] (CI != 0)            18            67     307
  0.05        persistence_causal_ema_hi_minus_no_forecast_baseline      engine_false_alarm +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05        persistence_causal_ema_hi_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05     persistence_causal_ema_hi_minus_hi_linear_extrapolation     effective_lead_time +0.220 [-2.063, +2.453] (CI spans 0)           217           136      39
  0.05     persistence_causal_ema_hi_minus_hi_linear_extrapolation lead_time_life_fraction +0.001 [-0.009, +0.012] (CI spans 0)           217           136      39
  0.05     persistence_causal_ema_hi_minus_hi_linear_extrapolation      engine_false_alarm +0.006 [-0.015, +0.027] (CI spans 0)            14            10     368
  0.05     persistence_causal_ema_hi_minus_hi_linear_extrapolation          missed_warning +0.001 [+0.000, +0.004] (CI spans 0)             1             0     391
  0.05          hi_linear_extrapolation_minus_no_forecast_baseline     effective_lead_time -0.874 [-3.142, +1.378] (CI spans 0)           132           228      32
  0.05          hi_linear_extrapolation_minus_no_forecast_baseline lead_time_life_fraction -0.004 [-0.014, +0.007] (CI spans 0)           132           228      32
  0.05          hi_linear_extrapolation_minus_no_forecast_baseline      engine_false_alarm -0.006 [-0.027, +0.015] (CI spans 0)            10            14     368
  0.05          hi_linear_extrapolation_minus_no_forecast_baseline          missed_warning -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.05                      persistence_minus_no_forecast_baseline     effective_lead_time +0.760 [-1.067, +2.609] (CI spans 0)           169           171      52
  0.05                      persistence_minus_no_forecast_baseline lead_time_life_fraction +0.005 [-0.004, +0.015] (CI spans 0)           169           171      52
  0.05                      persistence_minus_no_forecast_baseline      engine_false_alarm +0.009 [-0.012, +0.029] (CI spans 0)            13             9     370
  0.05                      persistence_minus_no_forecast_baseline          missed_warning -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.05                   persistence_minus_hi_linear_extrapolation     effective_lead_time +1.635 [-0.338, +3.693] (CI spans 0)           209           159      24
  0.05                   persistence_minus_hi_linear_extrapolation lead_time_life_fraction +0.009 [-0.001, +0.018] (CI spans 0)           209           159      24
  0.05                   persistence_minus_hi_linear_extrapolation      engine_false_alarm +0.014 [-0.008, +0.038] (CI spans 0)            17            10     365
  0.05                   persistence_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05                     linear_trend_minus_no_forecast_baseline     effective_lead_time    +5.115 [+3.916, +6.415] (CI != 0)           259            82      51
  0.05                     linear_trend_minus_no_forecast_baseline lead_time_life_fraction    +0.025 [+0.019, +0.031] (CI != 0)           259            82      51
  0.05                     linear_trend_minus_no_forecast_baseline      engine_false_alarm +0.009 [-0.007, +0.025] (CI spans 0)             8             5     379
  0.05                     linear_trend_minus_no_forecast_baseline          missed_warning -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.05                  linear_trend_minus_hi_linear_extrapolation     effective_lead_time    +5.989 [+3.924, +7.990] (CI != 0)           273            99      20
  0.05                  linear_trend_minus_hi_linear_extrapolation lead_time_life_fraction    +0.029 [+0.019, +0.038] (CI != 0)           273            99      20
  0.05                  linear_trend_minus_hi_linear_extrapolation      engine_false_alarm +0.014 [-0.003, +0.033] (CI spans 0)            13             6     373
  0.05                  linear_trend_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05                 hankel_dmd_local_minus_no_forecast_baseline     effective_lead_time    +4.713 [+3.491, +6.101] (CI != 0)           240            83      69
  0.05                 hankel_dmd_local_minus_no_forecast_baseline lead_time_life_fraction    +0.020 [+0.015, +0.026] (CI != 0)           240            83      69
  0.05                 hankel_dmd_local_minus_no_forecast_baseline      engine_false_alarm +0.014 [-0.002, +0.031] (CI spans 0)            10             4     378
  0.05                 hankel_dmd_local_minus_no_forecast_baseline          missed_warning -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.05              hankel_dmd_local_minus_hi_linear_extrapolation     effective_lead_time    +5.587 [+3.510, +7.740] (CI != 0)           243           123      26
  0.05              hankel_dmd_local_minus_hi_linear_extrapolation lead_time_life_fraction    +0.024 [+0.014, +0.034] (CI != 0)           243           123      26
  0.05              hankel_dmd_local_minus_hi_linear_extrapolation      engine_false_alarm    +0.020 [+0.001, +0.039] (CI != 0)            16             7     369
  0.05              hankel_dmd_local_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05    hankel_dmd_global_per_dataset_minus_no_forecast_baseline     effective_lead_time    +6.385 [+5.053, +7.787] (CI != 0)           300            68      24
  0.05    hankel_dmd_global_per_dataset_minus_no_forecast_baseline lead_time_life_fraction    +0.026 [+0.020, +0.034] (CI != 0)           300            68      24
  0.05    hankel_dmd_global_per_dataset_minus_no_forecast_baseline      engine_false_alarm +0.003 [-0.018, +0.024] (CI spans 0)            10             9     373
  0.05    hankel_dmd_global_per_dataset_minus_no_forecast_baseline          missed_warning -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.05 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation     effective_lead_time   +7.259 [+4.560, +10.065] (CI != 0)           269           118       5
  0.05 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation lead_time_life_fraction    +0.030 [+0.017, +0.044] (CI != 0)           269           118       5
  0.05 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation      engine_false_alarm +0.009 [-0.020, +0.037] (CI spans 0)            21            16     355
  0.05 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05                             lstm_minus_no_forecast_baseline     effective_lead_time    +6.308 [+4.982, +7.695] (CI != 0)           312            73       7
  0.05                             lstm_minus_no_forecast_baseline lead_time_life_fraction    +0.028 [+0.021, +0.035] (CI != 0)           312            73       7
  0.05                             lstm_minus_no_forecast_baseline      engine_false_alarm -0.007 [-0.027, +0.014] (CI spans 0)            10            12     370
  0.05                             lstm_minus_no_forecast_baseline          missed_warning -0.001 [-0.004, +0.000] (CI spans 0)             0             1     391
  0.05                          lstm_minus_hi_linear_extrapolation     effective_lead_time    +7.182 [+4.554, +9.811] (CI != 0)           278           105       9
  0.05                          lstm_minus_hi_linear_extrapolation lead_time_life_fraction    +0.031 [+0.019, +0.044] (CI != 0)           278           105       9
  0.05                          lstm_minus_hi_linear_extrapolation      engine_false_alarm -0.001 [-0.026, +0.025] (CI spans 0)            17            16     359
  0.05                          lstm_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.05                    lstm_minus_hankel_dmd_global_per_dataset     effective_lead_time -0.077 [-0.815, +0.631] (CI spans 0)           191           156      45
  0.05                    lstm_minus_hankel_dmd_global_per_dataset lead_time_life_fraction +0.001 [-0.002, +0.005] (CI spans 0)           191           156      45
  0.05                    lstm_minus_hankel_dmd_global_per_dataset      engine_false_alarm    -0.009 [-0.020, -0.000] (CI != 0)             2             6     384
  0.05                    lstm_minus_hankel_dmd_global_per_dataset          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10        persistence_causal_ema_hi_minus_no_forecast_baseline     effective_lead_time    -1.222 [-1.930, -0.567] (CI != 0)           107           123     162
  0.10        persistence_causal_ema_hi_minus_no_forecast_baseline lead_time_life_fraction    -0.005 [-0.008, -0.002] (CI != 0)           107           123     162
  0.10        persistence_causal_ema_hi_minus_no_forecast_baseline      engine_false_alarm    -0.010 [-0.020, -0.002] (CI != 0)             0             5     387
  0.10        persistence_causal_ema_hi_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10     persistence_causal_ema_hi_minus_hi_linear_extrapolation     effective_lead_time    -3.060 [-5.468, -0.712] (CI != 0)           182           164      46
  0.10     persistence_causal_ema_hi_minus_hi_linear_extrapolation lead_time_life_fraction    -0.014 [-0.025, -0.004] (CI != 0)           182           164      46
  0.10     persistence_causal_ema_hi_minus_hi_linear_extrapolation      engine_false_alarm +0.011 [-0.013, +0.037] (CI spans 0)            18            14     360
  0.10     persistence_causal_ema_hi_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10          hi_linear_extrapolation_minus_no_forecast_baseline     effective_lead_time +1.838 [-0.645, +4.387] (CI spans 0)           178           180      34
  0.10          hi_linear_extrapolation_minus_no_forecast_baseline lead_time_life_fraction +0.009 [-0.002, +0.021] (CI spans 0)           178           180      34
  0.10          hi_linear_extrapolation_minus_no_forecast_baseline      engine_false_alarm -0.021 [-0.048, +0.003] (CI spans 0)            13            21     358
  0.10          hi_linear_extrapolation_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                      persistence_minus_no_forecast_baseline     effective_lead_time -0.940 [-3.176, +1.265] (CI spans 0)           175           192      25
  0.10                      persistence_minus_no_forecast_baseline lead_time_life_fraction -0.004 [-0.014, +0.007] (CI spans 0)           175           192      25
  0.10                      persistence_minus_no_forecast_baseline      engine_false_alarm -0.015 [-0.043, +0.010] (CI spans 0)            15            20     357
  0.10                      persistence_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                   persistence_minus_hi_linear_extrapolation     effective_lead_time    -2.778 [-5.113, -0.472] (CI != 0)           167           195      30
  0.10                   persistence_minus_hi_linear_extrapolation lead_time_life_fraction    -0.013 [-0.023, -0.002] (CI != 0)           167           195      30
  0.10                   persistence_minus_hi_linear_extrapolation      engine_false_alarm +0.006 [-0.022, +0.034] (CI spans 0)            20            17     355
  0.10                   persistence_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                     linear_trend_minus_no_forecast_baseline     effective_lead_time    +4.117 [+2.797, +5.450] (CI != 0)           273            91      28
  0.10                     linear_trend_minus_no_forecast_baseline lead_time_life_fraction    +0.020 [+0.014, +0.026] (CI != 0)           273            91      28
  0.10                     linear_trend_minus_no_forecast_baseline      engine_false_alarm -0.005 [-0.022, +0.011] (CI spans 0)             8            10     374
  0.10                     linear_trend_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                  linear_trend_minus_hi_linear_extrapolation     effective_lead_time +2.279 [-0.092, +4.532] (CI spans 0)           246           124      22
  0.10                  linear_trend_minus_hi_linear_extrapolation lead_time_life_fraction    +0.011 [+0.000, +0.021] (CI != 0)           246           124      22
  0.10                  linear_trend_minus_hi_linear_extrapolation      engine_false_alarm +0.016 [-0.009, +0.041] (CI spans 0)            19            12     361
  0.10                  linear_trend_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                 hankel_dmd_local_minus_no_forecast_baseline     effective_lead_time    +3.639 [+2.298, +5.127] (CI != 0)           229           117      46
  0.10                 hankel_dmd_local_minus_no_forecast_baseline lead_time_life_fraction    +0.015 [+0.009, +0.021] (CI != 0)           229           117      46
  0.10                 hankel_dmd_local_minus_no_forecast_baseline      engine_false_alarm +0.013 [-0.003, +0.030] (CI spans 0)            11             6     375
  0.10                 hankel_dmd_local_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10              hankel_dmd_local_minus_hi_linear_extrapolation     effective_lead_time +1.801 [-0.891, +4.404] (CI spans 0)           206           159      27
  0.10              hankel_dmd_local_minus_hi_linear_extrapolation lead_time_life_fraction +0.006 [-0.006, +0.017] (CI spans 0)           206           159      27
  0.10              hankel_dmd_local_minus_hi_linear_extrapolation      engine_false_alarm    +0.034 [+0.008, +0.062] (CI != 0)            25            11     356
  0.10              hankel_dmd_local_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10    hankel_dmd_global_per_dataset_minus_no_forecast_baseline     effective_lead_time    +5.003 [+3.704, +6.323] (CI != 0)           303            71      18
  0.10    hankel_dmd_global_per_dataset_minus_no_forecast_baseline lead_time_life_fraction    +0.021 [+0.015, +0.028] (CI != 0)           303            71      18
  0.10    hankel_dmd_global_per_dataset_minus_no_forecast_baseline      engine_false_alarm -0.008 [-0.026, +0.011] (CI spans 0)            10            14     368
  0.10    hankel_dmd_global_per_dataset_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation     effective_lead_time    +3.165 [+0.329, +6.010] (CI != 0)           239           144       9
  0.10 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation lead_time_life_fraction +0.012 [-0.001, +0.025] (CI spans 0)           239           144       9
  0.10 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation      engine_false_alarm +0.014 [-0.015, +0.046] (CI spans 0)            26            20     346
  0.10 hankel_dmd_global_per_dataset_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                             lstm_minus_no_forecast_baseline     effective_lead_time    +7.180 [+5.672, +8.532] (CI != 0)           306            68      18
  0.10                             lstm_minus_no_forecast_baseline lead_time_life_fraction    +0.032 [+0.024, +0.039] (CI != 0)           306            68      18
  0.10                             lstm_minus_no_forecast_baseline      engine_false_alarm -0.009 [-0.030, +0.011] (CI spans 0)            10            14     368
  0.10                             lstm_minus_no_forecast_baseline          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                          lstm_minus_hi_linear_extrapolation     effective_lead_time    +5.341 [+2.560, +8.207] (CI != 0)           257           125      10
  0.10                          lstm_minus_hi_linear_extrapolation lead_time_life_fraction    +0.023 [+0.010, +0.035] (CI != 0)           257           125      10
  0.10                          lstm_minus_hi_linear_extrapolation      engine_false_alarm +0.012 [-0.017, +0.043] (CI spans 0)            25            19     348
  0.10                          lstm_minus_hi_linear_extrapolation          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
  0.10                    lstm_minus_hankel_dmd_global_per_dataset     effective_lead_time    +2.176 [+1.298, +3.003] (CI != 0)           261            87      44
  0.10                    lstm_minus_hankel_dmd_global_per_dataset lead_time_life_fraction    +0.011 [+0.006, +0.014] (CI != 0)           261            87      44
  0.10                    lstm_minus_hankel_dmd_global_per_dataset      engine_false_alarm -0.001 [-0.018, +0.015] (CI spans 0)             7             7     378
  0.10                    lstm_minus_hankel_dmd_global_per_dataset          missed_warning +0.000 [+0.000, +0.000] (CI spans 0)             0             0     392
```

## 4. Answers Strictly From Saved Data (Matched False-Alarm Budgets)

### (a) Does Forecasting Beat `no_forecast_baseline`?
- **α=0.02 | lstm − No-Forecast:** `+7.35` cycles (`[+5.98, +8.70]`, excludes 0)
- **α=0.02 | hankel_dmd_global_per_dataset − No-Forecast:** `+3.93` cycles (`[+2.51, +5.33]`, excludes 0)
- **α=0.02 | hankel_dmd_local − No-Forecast:** `+5.47` cycles (`[+4.17, +6.76]`, excludes 0)
- **α=0.02 | linear_trend − No-Forecast:** `+4.68` cycles (`[+3.49, +5.98]`, excludes 0)
- **α=0.02 | persistence_causal_ema_hi − No-Forecast:** `-0.57` cycles (`[-0.93, -0.25]`, excludes 0)
- **α=0.05 | lstm − No-Forecast:** `+6.31` cycles (`[+4.98, +7.69]`, excludes 0)
- **α=0.05 | hankel_dmd_global_per_dataset − No-Forecast:** `+6.38` cycles (`[+5.05, +7.79]`, excludes 0)
- **α=0.05 | hankel_dmd_local − No-Forecast:** `+4.71` cycles (`[+3.49, +6.10]`, excludes 0)
- **α=0.05 | linear_trend − No-Forecast:** `+5.11` cycles (`[+3.92, +6.41]`, excludes 0)
- **α=0.05 | persistence_causal_ema_hi − No-Forecast:** `-0.65` cycles (`[-0.91, -0.43]`, excludes 0)
- **α=0.10 | lstm − No-Forecast:** `+7.18` cycles (`[+5.67, +8.53]`, excludes 0)
- **α=0.10 | hankel_dmd_global_per_dataset − No-Forecast:** `+5.00` cycles (`[+3.70, +6.32]`, excludes 0)
- **α=0.10 | hankel_dmd_local − No-Forecast:** `+3.64` cycles (`[+2.30, +5.13]`, excludes 0)
- **α=0.10 | linear_trend − No-Forecast:** `+4.12` cycles (`[+2.80, +5.45]`, excludes 0)
- **α=0.10 | persistence_causal_ema_hi − No-Forecast:** `-1.22` cycles (`[-1.93, -0.57]`, excludes 0)

### (b) Does Forecasting Beat `hi_linear_extrapolation` (No Sensor Model)?
- **α=0.02 | lstm − HI Linear Extrap:** `+10.60` cycles (`[+8.28, +12.82]`, excludes 0)
- **α=0.02 | hankel_dmd_global_per_dataset − HI Linear Extrap:** `+7.17` cycles (`[+4.83, +9.53]`, excludes 0)
- **α=0.02 | hankel_dmd_local − HI Linear Extrap:** `+8.72` cycles (`[+6.74, +10.80]`, excludes 0)
- **α=0.02 | linear_trend − HI Linear Extrap:** `+7.93` cycles (`[+5.97, +9.75]`, excludes 0)
- **α=0.02 | persistence_causal_ema_hi − HI Linear Extrap:** `+2.68` cycles (`[+0.85, +4.41]`, excludes 0)
- **α=0.05 | lstm − HI Linear Extrap:** `+7.18` cycles (`[+4.55, +9.81]`, excludes 0)
- **α=0.05 | hankel_dmd_global_per_dataset − HI Linear Extrap:** `+7.26` cycles (`[+4.56, +10.06]`, excludes 0)
- **α=0.05 | hankel_dmd_local − HI Linear Extrap:** `+5.59` cycles (`[+3.51, +7.74]`, excludes 0)
- **α=0.05 | linear_trend − HI Linear Extrap:** `+5.99` cycles (`[+3.92, +7.99]`, excludes 0)
- **α=0.05 | persistence_causal_ema_hi − HI Linear Extrap:** `+0.22` cycles (`[-2.06, +2.45]`, CI includes 0)
- **α=0.10 | lstm − HI Linear Extrap:** `+5.34` cycles (`[+2.56, +8.21]`, excludes 0)
- **α=0.10 | hankel_dmd_global_per_dataset − HI Linear Extrap:** `+3.16` cycles (`[+0.33, +6.01]`, excludes 0)
- **α=0.10 | hankel_dmd_local − HI Linear Extrap:** `+1.80` cycles (`[-0.89, +4.40]`, CI includes 0)
- **α=0.10 | linear_trend − HI Linear Extrap:** `+2.28` cycles (`[-0.09, +4.53]`, CI includes 0)
- **α=0.10 | persistence_causal_ema_hi − HI Linear Extrap:** `-3.06` cycles (`[-5.47, -0.71]`, excludes 0)

### (c) Does Matched-FA Evaluation Separate `lstm` From `hankel_dmd_global_per_dataset`?
- **α=0.02 | LSTM − Global DMD:** `+3.43` cycles (`[+2.69, +4.15]`, excludes 0)
- **α=0.05 | LSTM − Global DMD:** `-0.08` cycles (`[-0.81, +0.63]`, CI includes 0)
- **α=0.10 | LSTM − Global DMD:** `+2.18` cycles (`[+1.30, +3.00]`, excludes 0)

## 5. Complete Compute Cost Table (Including Seed-0 Timed DMD Grids)

```text
                        model                     device  n_params  tuning_1seed_sec  tuning_full_grid_sec  fit_1seed_sec  predict_ms_per_1k  total_1seed_tune_plus_fit_sec                                tuning_note
                  persistence                CPU (NumPy)         0              0.00                  0.00         0.0000               0.48                           0.00                                  No tuning
                 linear_trend                CPU (NumPy)         0              5.60                 27.98         0.0000               3.82                           5.60   6 cfgs/seed measured on Seed 0 (x5 est.)
             hankel_dmd_local                CPU (NumPy)         0            121.25                606.23         0.0000             119.53                         121.25  48 cfgs/seed measured on Seed 0 (x5 est.)
hankel_dmd_global_per_dataset                CPU (NumPy)         0            179.39                896.95         0.6778              34.68                         180.07 120 cfgs/seed measured on Seed 0 (x5 est.)
                         lstm CUDA (RTX 5050 Laptop GPU)    103664            745.88               2237.65        78.6107              14.47                         824.49              3-seed x 12-cfg grid measured
```

## 6. Figures

- `reports/figures/warning_matched_tradeoff_curves.png` ("operating points were calibrated on VAL; curves swept for illustration")
- `reports/figures/warning_matched_alpha_comparison.png`
- `reports/figures/warning_hi_examples.png`, `reports/figures/warning_lead_time_dist.png`

---

## Appendix A — Stage 8 Shared-Threshold Results (Different Operating Points)

- **Warning:** Models below share one LSTM-calibrated threshold per seed and sit at different realized FA rates (`2.8%–31.0%`), retained strictly for archival reference.
```text
                        model  lead_time_mean  lead_time_ci95_low  lead_time_ci95_high  false_alarm_rate_engine_mean  missed_warning_rate_mean
         no_forecast_baseline         47.5372             43.9522              49.7939                        0.0280                    0.0187
                  persistence         98.1308             92.3555             102.8735                        0.3103                    0.0000
             hankel_dmd_local         59.6393             56.0421              63.2196                        0.0692                    0.0000
hankel_dmd_global_per_dataset         66.3458             61.8677              69.4978                        0.0822                    0.0000
                         lstm         64.4692             60.6259              67.2053                        0.0617                    0.0000
```

### Appendix A2 — Causal PCA Health Indicator Quality (`TRAIN & VAL`)
```text
    variant split dataset  explained_var_pc1  monotonicity_signed  trendability_spearman  quality_score
per_dataset train   FD001             0.6345               0.1450                 0.8766         1.0216
per_dataset train   FD002             0.3797              -0.0789                 0.7405         0.6616
per_dataset train   FD003             0.4909               0.1247                 0.8749         0.9997
per_dataset train   FD004             0.4077              -0.0571                 0.7447         0.6876
per_dataset train unified             0.4412              -0.0108                 0.7802         0.7693
per_dataset   val   FD001             0.6345               0.1572                 0.9166         1.0739
per_dataset   val   FD002             0.3797              -0.0814                 0.7529         0.6715
per_dataset   val   FD003             0.4909               0.1287                 0.8819         1.0106
per_dataset   val   FD004             0.4077              -0.0600                 0.7434         0.6834
per_dataset   val unified             0.4413              -0.0104                 0.7910         0.7806
     pooled train   FD001             0.3887               0.1491                 0.8786         1.0276
     pooled train   FD002             0.3887              -0.2243                 0.6095         0.3852
     pooled train   FD003             0.3887               0.1570                 0.8877         1.0447
     pooled train   FD004             0.3887              -0.2217                 0.6111         0.3895
     pooled train unified             0.3887              -0.1168                 0.6874         0.5706
     pooled   val   FD001             0.3887               0.1601                 0.9210         1.0811
     pooled   val   FD002             0.3887              -0.2301                 0.6227         0.3927
     pooled   val   FD003             0.3887               0.1555                 0.8963         1.0518
     pooled   val   FD004             0.3887              -0.2259                 0.6121         0.3862
     pooled   val unified             0.3887              -0.1188                 0.6999         0.5811
```

### Appendix A3 — Secondary Censored Cohort (`test_truncated`, Shared Threshold — Never Mixed Into Primary)
```text
                        model  warned_rate_mean  lead_time_mean  false_alarm_rate_engine_mean
         no_forecast_baseline            0.3185         52.2054                        0.0157
                  persistence            0.6183        112.0866                        0.2431
             hankel_dmd_local            0.4065         65.7457                        0.0334
hankel_dmd_global_per_dataset            0.4438         73.1323                        0.0605
                         lstm            0.4399         71.7530                        0.0528
```

# Stage 8 Warning Module Report (Maintenance-Support Prototype)

- **Git Commit:** `293f58298a34c65ffe69ea21a8a630989c2c5311`
- **Warning Config SHA-256 (`configs/warning.yaml`):** `c9d8ee566d8604eae2af16605f90dfefe0a7dea5fa80b7f3d6476625604c3a2a`
- **Scope & Prototype Notice:** This module evaluates a forecast-based early-warning prototype strictly on **simulated C-MAPSS data**. It is **NOT a failure-date predictor** or calibrated RUL model. RUL estimation is deferred to future work, noting that `test_truncated` engines used in Stage 1B–7 forecasting splits cannot be reused for an uncontaminated RUL evaluation without dedicated re-splitting.

## 1. Causal PCA Health Indicator Quality (TRAIN & VAL Only)

- Candidates evaluated: `pooled` (one PCA over all unified TRAIN engines) vs `per_dataset` (one PCA per `FD001..FD004` fit on TRAIN engines), sign-oriented positively with cycle age, TRAIN min-max scaled, and causally EMA-smoothed (`alpha=0.25`).
- **VAL HI Choice (`per_dataset` won in 5/5 seeds):** `per_dataset` PCA achieves VAL unified Spearman trendability `0.7910` (quality `0.7806`) vs `pooled` `0.6999` (quality `0.5811`), because a single pooled PC1 degrades multi-regime `FD002/FD004` trendability.
- **Sign vs Trendability Note:** Even under causal EMA smoothing, multi-regime `FD002/FD004` trajectories exhibit small residual zigzags across the flat healthy plateau (yielding near-zero signed cycle-difference counts), whereas overall rank correlation with age remains high (`Spearman ~ 0.74–0.92`).
```text
    variant split dataset  explained_var_pc1  explained_var_top3  monotonicity_abs  monotonicity_signed  trendability_spearman  quality_score
per_dataset train   FD001             0.6345              0.8013            0.1546               0.1450                 0.8766         1.0216
per_dataset train   FD002             0.3797              0.7449            0.1053              -0.0789                 0.7405         0.6616
per_dataset train   FD003             0.4909              0.8157            0.1303               0.1247                 0.8749         0.9997
per_dataset train   FD004             0.4077              0.7849            0.0839              -0.0571                 0.7447         0.6876
per_dataset train unified             0.4412              0.7769            0.1083              -0.0108                 0.7802         0.7693
per_dataset   val   FD001             0.6345              0.8013            0.1609               0.1572                 0.9166         1.0739
per_dataset   val   FD002             0.3797              0.7449            0.1073              -0.0814                 0.7529         0.6715
per_dataset   val   FD003             0.4909              0.8157            0.1348               0.1287                 0.8819         1.0106
per_dataset   val   FD004             0.4077              0.7849            0.0805              -0.0600                 0.7434         0.6834
per_dataset   val unified             0.4413              0.7769            0.1094              -0.0104                 0.7910         0.7806
     pooled train   FD001             0.3887              0.8107            0.1577               0.1491                 0.8786         1.0276
     pooled train   FD002             0.3887              0.8107            0.2258              -0.2243                 0.6095         0.3852
     pooled train   FD003             0.3887              0.8107            0.1637               0.1570                 0.8877         1.0447
     pooled train   FD004             0.3887              0.8107            0.2228              -0.2217                 0.6111         0.3895
     pooled train unified             0.3887              0.8107            0.2064              -0.1168                 0.6874         0.5706
     pooled   val   FD001             0.3887              0.8107            0.1665               0.1601                 0.9210         1.0811
     pooled   val   FD002             0.3887              0.8107            0.2306              -0.2301                 0.6227         0.3927
     pooled   val   FD003             0.3887              0.8107            0.1612               0.1555                 0.8963         1.0518
     pooled   val   FD004             0.3887              0.8107            0.2266              -0.2259                 0.6121         0.3862
     pooled   val unified             0.3887              0.8107            0.2103              -0.1188                 0.6999         0.5811
```

## 2. Calibrated Thresholds & Consecutive Rule (`k`) on TRAIN + VAL

```text
 seed  hi_variant  critical_threshold  warning_threshold  consecutive_k  val_engine_false_alarm_rate  val_missed_warning_rate  val_mean_lead_time
    0 per_dataset              0.6242              0.465              2                       0.0476                      0.0             65.4623
    1 per_dataset              0.6243              0.455              3                       0.0431                      0.0             65.7170
    2 per_dataset              0.6148              0.460              2                       0.0474                      0.0             67.6038
    3 per_dataset              0.6294              0.460              3                       0.0431                      0.0             66.6792
    4 per_dataset              0.5972              0.460              2                       0.0383                      0.0             58.7075
```

## 3. PRIMARY Evaluation Cohort (`source = train_full`, Observed Failure Only)

- Every forecast model is shown directly beside `no_forecast_baseline` (which applies the exact same threshold and consecutive `k` rule strictly to current/past causal observed HI). Intervals are 95% engine-level bootstrap CIs (`B=2000`) over unique held-out test engines.
```text
dataset                         model  n_unique_engines                        lead_ci95         fa_eng_ci95      missed_ci95  critical_warned_rate_mean    crit_lead_ci95
unified          no_forecast_baseline               392     47.5 [44.0, 49.8] (med=41.9)    2.8% [0.9, 3.6%] 1.9% [0.6, 2.8%]                      0.720 15.1 [13.9, 16.2]
unified                   persistence               392    98.1 [92.4, 102.9] (med=84.4) 31.0% [25.1, 33.6%] 0.0% [0.0, 0.0%]                      1.000 29.2 [27.2, 30.4]
unified              hankel_dmd_local               392     59.6 [56.0, 63.2] (med=52.4)    6.9% [4.3, 9.0%] 0.0% [0.0, 0.0%]                      0.931 22.0 [20.3, 22.9]
unified hankel_dmd_global_per_dataset               392     66.3 [61.9, 69.5] (med=58.4)   8.2% [5.1, 10.5%] 0.0% [0.0, 0.0%]                      0.905 27.4 [25.3, 28.6]
unified                          lstm               392     64.5 [60.6, 67.2] (med=58.4)    6.2% [3.4, 8.0%] 0.0% [0.0, 0.0%]                      0.950 27.4 [25.3, 28.4]
  FD001          no_forecast_baseline                51     57.2 [50.6, 64.0] (med=51.0)    2.7% [0.0, 5.9%] 0.0% [0.0, 0.0%]                      1.000 22.0 [19.1, 24.0]
  FD001                   persistence                51     86.6 [73.9, 97.7] (med=72.8) 21.3% [10.8, 32.4%] 0.0% [0.0, 0.0%]                      1.000 34.7 [30.5, 38.6]
  FD001              hankel_dmd_local                51     63.6 [55.8, 71.1] (med=55.8)   5.3% [0.0, 13.7%] 0.0% [0.0, 0.0%]                      1.000 29.0 [26.3, 31.3]
  FD001 hankel_dmd_global_per_dataset                51     82.0 [71.2, 93.2] (med=68.4)  16.0% [7.2, 27.5%] 0.0% [0.0, 0.0%]                      1.000 40.7 [35.9, 44.9]
  FD001                          lstm                51     79.6 [70.5, 88.7] (med=70.2)  10.7% [3.9, 21.6%] 0.0% [0.0, 0.0%]                      1.000 41.4 [37.5, 44.9]
  FD002          no_forecast_baseline               143     27.5 [24.4, 29.0] (med=26.9)    0.0% [0.0, 0.0%] 5.1% [1.5, 7.5%]                      0.446    7.5 [5.9, 8.7]
  FD002                   persistence               143     80.0 [70.8, 85.8] (med=67.6) 17.9% [11.9, 24.1%] 0.0% [0.0, 0.0%]                      1.000 21.4 [19.2, 22.5]
  FD002              hankel_dmd_local               143     36.9 [33.6, 38.8] (med=34.6)    0.0% [0.0, 0.0%] 0.0% [0.0, 0.0%]                      0.826 12.3 [10.2, 13.4]
  FD002 hankel_dmd_global_per_dataset               143     43.5 [38.9, 45.3] (med=42.0)    0.0% [0.0, 0.0%] 0.0% [0.0, 0.0%]                      0.800 18.4 [14.5, 19.2]
  FD002                          lstm               143     43.4 [39.4, 44.9] (med=41.0)    0.0% [0.0, 0.0%] 0.0% [0.0, 0.0%]                      0.872 15.9 [13.3, 17.0]
  FD003          no_forecast_baseline                56     60.0 [51.8, 66.6] (med=49.6)   6.7% [0.0, 10.7%] 0.0% [0.0, 0.0%]                      1.000 17.8 [16.0, 20.2]
  FD003                   persistence                56     83.4 [73.3, 93.8] (med=68.0) 26.7% [14.3, 36.6%] 0.0% [0.0, 0.0%]                      1.000 28.4 [25.4, 31.2]
  FD003              hankel_dmd_local                56     69.3 [61.1, 76.5] (med=59.0)  12.0% [3.0, 17.9%] 0.0% [0.0, 0.0%]                      1.000 29.2 [27.2, 31.8]
  FD003 hankel_dmd_global_per_dataset                56     82.8 [73.3, 92.6] (med=70.6) 25.3% [12.5, 35.7%] 0.0% [0.0, 0.0%]                      1.000 33.9 [31.2, 38.1]
  FD003                          lstm                56     80.7 [72.3, 88.9] (med=68.2)  20.0% [8.9, 29.2%] 0.0% [0.0, 0.0%]                      1.000 36.6 [34.0, 39.9]
  FD004          no_forecast_baseline               142     59.2 [53.6, 64.2] (med=49.9)    4.2% [0.7, 6.3%] 0.0% [0.0, 0.0%]                      0.779 14.6 [13.0, 16.7]
  FD004                   persistence               142 127.1 [117.0, 138.1] (med=116.9) 50.0% [38.3, 54.6%] 0.0% [0.0, 0.0%]                      1.000 35.4 [31.7, 38.0]
  FD004              hankel_dmd_local               142     77.6 [71.0, 85.4] (med=67.2)  12.6% [7.4, 18.0%] 0.0% [0.0, 0.0%]                      0.984 24.3 [22.1, 26.5]
  FD004 hankel_dmd_global_per_dataset               142     77.1 [70.3, 83.4] (med=67.1)   6.8% [2.5, 10.2%] 0.0% [0.0, 0.0%]                      0.937 26.7 [24.8, 30.1]
  FD004                          lstm               142     73.7 [68.4, 79.3] (med=67.0)    5.3% [1.4, 7.0%] 0.0% [0.0, 0.0%]                      0.989 28.2 [26.1, 30.7]
```

### Paired Engine Bootstrap Contrasts (`Unified Primary`, 95% CI)
```text
                                              comparison              metric  n_unique_engines                         diff_ci95  n_lhs_gt_rhs  n_lhs_lt_rhs  n_ties
                  persistence_minus_no_forecast_baseline effective_lead_time               392 +50.67 [+46.84, +54.73] (CI != 0)           392             0       0
                  persistence_minus_no_forecast_baseline           lead_time               392 +50.66 [+46.83, +54.73] (CI != 0)           392             0       0
                  persistence_minus_no_forecast_baseline  engine_false_alarm               392    +0.27 [+0.23, +0.32] (CI != 0)           115             0     277
                  persistence_minus_no_forecast_baseline      missed_warning               392    -0.02 [-0.03, -0.01] (CI != 0)             0             9     383
                  persistence_minus_no_forecast_baseline  critical_lead_time               282 +16.85 [+15.41, +18.39] (CI != 0)           282             0       0
             hankel_dmd_local_minus_no_forecast_baseline effective_lead_time               392 +12.67 [+11.16, +14.34] (CI != 0)           368            11      13
             hankel_dmd_local_minus_no_forecast_baseline           lead_time               392 +12.65 [+11.13, +14.33] (CI != 0)           368            11      13
             hankel_dmd_local_minus_no_forecast_baseline  engine_false_alarm               392    +0.05 [+0.03, +0.07] (CI != 0)            21             0     371
             hankel_dmd_local_minus_no_forecast_baseline      missed_warning               392    -0.02 [-0.03, -0.01] (CI != 0)             0             9     383
             hankel_dmd_local_minus_no_forecast_baseline  critical_lead_time               282 +11.02 [+10.37, +11.70] (CI != 0)           281             1       0
hankel_dmd_global_per_dataset_minus_no_forecast_baseline effective_lead_time               392 +18.82 [+17.43, +20.27] (CI != 0)           379             9       4
hankel_dmd_global_per_dataset_minus_no_forecast_baseline           lead_time               392 +18.80 [+17.42, +20.25] (CI != 0)           378            10       4
hankel_dmd_global_per_dataset_minus_no_forecast_baseline  engine_false_alarm               392    +0.06 [+0.04, +0.08] (CI != 0)            24             0     368
hankel_dmd_global_per_dataset_minus_no_forecast_baseline      missed_warning               392    -0.02 [-0.03, -0.01] (CI != 0)             0             9     383
hankel_dmd_global_per_dataset_minus_no_forecast_baseline  critical_lead_time               281 +17.00 [+16.10, +17.93] (CI != 0)           279             2       0
                         lstm_minus_no_forecast_baseline effective_lead_time               392 +17.05 [+15.90, +18.21] (CI != 0)           377            12       3
                         lstm_minus_no_forecast_baseline           lead_time               392 +17.04 [+15.90, +18.20] (CI != 0)           377            12       3
                         lstm_minus_no_forecast_baseline  engine_false_alarm               392    +0.03 [+0.02, +0.06] (CI != 0)            17             1     374
                         lstm_minus_no_forecast_baseline      missed_warning               392    -0.02 [-0.03, -0.01] (CI != 0)             0             9     383
                         lstm_minus_no_forecast_baseline  critical_lead_time               282 +17.97 [+17.26, +18.66] (CI != 0)           280             1       1
                lstm_minus_hankel_dmd_global_per_dataset effective_lead_time               392    -1.76 [-2.61, -0.95] (CI != 0)           163           192      37
                lstm_minus_hankel_dmd_global_per_dataset           lead_time               392    -1.76 [-2.61, -0.95] (CI != 0)           163           192      37
                lstm_minus_hankel_dmd_global_per_dataset  engine_false_alarm               392    -0.02 [-0.03, -0.01] (CI != 0)             1            11     380
                lstm_minus_hankel_dmd_global_per_dataset      missed_warning               392 +0.00 [+0.00, +0.00] (CI spans 0)             0             0     392
                lstm_minus_hankel_dmd_global_per_dataset  critical_lead_time               349    +1.19 [+0.65, +1.74] (CI != 0)           216           106      27
```

## 4. Does Forecasting Help Over the No-Forecast Baseline?

- **Persistence Forecast vs No-Forecast Baseline (Unified Primary):** effective lead-time delta = `+50.67` cycles (`[+46.84, +54.73]`, statistically different from 0); healthy false-alarm rate delta = `+27.42%` (`[+23.38%, +31.63%]`, statistically different from 0).
- **Hankel-DMD (Local) vs No-Forecast Baseline (Unified Primary):** effective lead-time delta = `+12.67` cycles (`[+11.16, +14.34]`, statistically different from 0); healthy false-alarm rate delta = `+4.55%` (`[+2.68%, +6.51%]`, statistically different from 0).
- **Hankel-DMD (Global) vs No-Forecast Baseline (Unified Primary):** effective lead-time delta = `+18.82` cycles (`[+17.43, +20.27]`, statistically different from 0); healthy false-alarm rate delta = `+5.57%` (`[+3.57%, +8.12%]`, statistically different from 0).
- **LSTM (Tuned) vs No-Forecast Baseline (Unified Primary):** effective lead-time delta = `+17.05` cycles (`[+15.90, +18.21]`, statistically different from 0); healthy false-alarm rate delta = `+3.49%` (`[+1.79%, +5.53%]`, statistically different from 0).
- **Operating-Point & Trade-Off Interpretation:** At the VAL-fixed thresholds (median `0.460`, `k=2..3`), learned multi-step forecasters (`LSTM`: `64.5` cycles lead, `6.2%` FA; `Global DMD`: `66.3` cycles lead, `8.2%` FA) warn earlier than `No-Forecast` (`47.5` cycles lead, `2.8%` FA) and cut missed warnings from `1.9%` to `0.0%` (whereas unsmoothed `Persistence` reaches `31.0%` healthy FA). On `warning_tradeoff_sweep.png`, the curves lie close together and differences between `LSTM` and `Global DMD` are modest, consistent with Stage 6 forecast margins.

## 5. SECONDARY Censored Cohort (`source = test_truncated`, CENSORED — Never Mixed Into Primary)

- Notice: `life_total = last_observed_cycle + RUL` makes these trajectories right-censored for warning purposes; lead times below measure `life_total - first_warning_cycle` conditional on raising a warning before `last_observed_cycle`.
```text
dataset                         model  n_unique_engines  warned_rate_mean censored_lead_vs_life_total  false_alarm_rate_engine_mean
unified          no_forecast_baseline               367             0.318           52.2 [47.0, 59.3]                         0.016
unified                   persistence               367             0.618        112.1 [105.4, 119.7]                         0.243
unified              hankel_dmd_local               367             0.407           65.7 [59.5, 72.6]                         0.033
unified hankel_dmd_global_per_dataset               367             0.444           73.1 [66.3, 79.1]                         0.061
unified                          lstm               367             0.440           71.8 [66.0, 77.3]                         0.053
  FD001          no_forecast_baseline                52             0.307           46.0 [39.9, 62.4]                         0.013
  FD001                   persistence                52             0.493          84.0 [70.7, 104.7]                         0.080
  FD001              hankel_dmd_local                52             0.373           53.4 [45.1, 64.7]                         0.013
  FD001 hankel_dmd_global_per_dataset                52             0.440           74.1 [60.7, 90.2]                         0.053
  FD001                          lstm                52             0.453           77.5 [65.3, 92.8]                         0.067
  FD002          no_forecast_baseline               137             0.240           33.2 [28.9, 38.4]                         0.000
  FD002                   persistence               137             0.576         104.5 [92.8, 113.6]                         0.221
  FD002              hankel_dmd_local               137             0.319           44.6 [37.5, 53.0]                         0.011
  FD002 hankel_dmd_global_per_dataset               137             0.355           47.2 [43.5, 54.3]                         0.000
  FD002                          lstm               137             0.340           46.2 [42.7, 53.1]                         0.000
  FD003          no_forecast_baseline                57             0.493           67.7 [51.5, 74.8]                         0.053
  FD003                   persistence                57             0.600         100.8 [82.6, 116.3]                         0.267
  FD003              hankel_dmd_local                57             0.547           78.3 [63.8, 87.3]                         0.080
  FD003 hankel_dmd_global_per_dataset                57             0.600          95.1 [76.1, 104.6]                         0.187
  FD003                          lstm                57             0.587          93.7 [76.5, 101.3]                         0.173
  FD004          no_forecast_baseline               121             0.335           57.6 [49.9, 76.5]                         0.018
  FD004                   persistence               121             0.730        130.4 [121.6, 146.1]                         0.330
  FD004              hankel_dmd_local               121             0.458           78.4 [69.4, 95.4]                         0.047
  FD004 hankel_dmd_global_per_dataset               121             0.475           81.0 [70.3, 95.8]                         0.076
  FD004                          lstm               121             0.481           76.9 [68.3, 90.1]                         0.053
```

## 6. Figures

- `reports/figures/warning_hi_examples.png`
- `reports/figures/warning_lead_time_dist.png`
- `reports/figures/warning_tradeoff_sweep.png` (threshold sweep labeled illustration only; operating point fixed strictly on VAL)

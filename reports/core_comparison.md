# Stage 6 Core Held-Out Test Comparison: Hankel-DMD vs LSTM

- **Frozen Commit Hash:** `ba8fe70ff16352d18a33c761c193140593042d22` (`pre-test-freeze` baseline)
- **Frozen Config SHA-256:** `506a62bac5d433f23a03befcfd060d1550ff6c4a772b76241671df0f1e2df787`
- **Evaluation Protocol:** Strictly held-out TEST splits (`allow_test=True`) across seeds `0–4` (`unified`), plus secondary Legacy `FD001`-only protocol (`train_FD001` 100 engines, seeds `42..404`).

## 1. Test Split Size & Excluded Near-Zero MAPE Counts (5-Seed Mean)

*(Note: `mape_excluded_points` reports total near-zero `< 0.05` targets accumulated by each `run_evaluation` pass.)*

```text
                                             n_engines  n_windows  mape_excluded_points
cohort               dataset source                                                    
all                  unified all                 203.4    29363.6                2299.8
full_run_per_dataset FD001   train_full           15.0     2361.0                1543.8
                     FD002   train_full           39.0     6330.2                1543.8
                     FD003   train_full           15.0     2861.8                1543.8
                     FD004   train_full           38.0     7090.8                1543.8
per_dataset          FD001   all                  29.4     3645.2                2299.8
                     FD002   all                  74.0     9518.2                2299.8
                     FD003   all                  29.6     4709.2                2299.8
                     FD004   all                  70.4    11491.0                2299.8
per_source           unified test_truncated       96.4    10719.8                 756.0
                             train_full          107.0    18643.8                1543.8
```

## 2. Primary Unified Normalized RMSE (`rmse` at h=1,5,10,20)

```text
horizon                                                    1                5                10               20
dataset source model                                                                                            
unified all    hankel_dmd_global_per_dataset  0.0736 ± 0.0006  0.0741 ± 0.0005  0.0751 ± 0.0007  0.0786 ± 0.0006
               hankel_dmd_local               0.0776 ± 0.0006  0.0771 ± 0.0005  0.0786 ± 0.0008  0.0850 ± 0.0008
               linear_trend                   0.0774 ± 0.0006  0.0797 ± 0.0004  0.0831 ± 0.0008  0.0926 ± 0.0008
               lstm                           0.0732 ± 0.0006  0.0733 ± 0.0005  0.0738 ± 0.0007  0.0758 ± 0.0006
               persistence                    0.1022 ± 0.0009  0.1028 ± 0.0007  0.1039 ± 0.0010  0.1092 ± 0.0009
```

### Cumulative Mean Normalized RMSE (`rmse_cum` over first h steps)

```text
horizon                                                    1                5                10               20
dataset source model                                                                                            
unified all    hankel_dmd_global_per_dataset  0.0736 ± 0.0006  0.0738 ± 0.0005  0.0742 ± 0.0006  0.0755 ± 0.0006
               hankel_dmd_local               0.0776 ± 0.0006  0.0771 ± 0.0005  0.0775 ± 0.0006  0.0796 ± 0.0006
               linear_trend                   0.0774 ± 0.0006  0.0785 ± 0.0005  0.0801 ± 0.0006  0.0841 ± 0.0006
               lstm                           0.0732 ± 0.0006  0.0733 ± 0.0005  0.0734 ± 0.0006  0.0741 ± 0.0006
               persistence                    0.1022 ± 0.0009  0.1025 ± 0.0008  0.1029 ± 0.0008  0.1047 ± 0.0008
```

## 3. Breakdown by Dataset (`FD001..FD004`), Source (`train_full` vs `test_truncated`), and Full-Run-Only Per Dataset

### Per Dataset (`rmse` at h=1, 5, 10, 20)
```text
horizon                                                    1                5                10               20
dataset source model                                                                                            
FD001   all    hankel_dmd_global_per_dataset  0.0484 ± 0.0003  0.0488 ± 0.0002  0.0499 ± 0.0002  0.0532 ± 0.0005
               hankel_dmd_local               0.0510 ± 0.0004  0.0513 ± 0.0002  0.0536 ± 0.0003  0.0607 ± 0.0007
               linear_trend                   0.0509 ± 0.0003  0.0522 ± 0.0003  0.0546 ± 0.0004  0.0613 ± 0.0006
               lstm                           0.0484 ± 0.0004  0.0484 ± 0.0003  0.0490 ± 0.0004  0.0507 ± 0.0002
               persistence                    0.0672 ± 0.0005  0.0675 ± 0.0004  0.0690 ± 0.0004  0.0746 ± 0.0006
FD002   all    hankel_dmd_global_per_dataset  0.0834 ± 0.0006  0.0838 ± 0.0005  0.0848 ± 0.0008  0.0883 ± 0.0009
               hankel_dmd_local               0.0882 ± 0.0006  0.0872 ± 0.0004  0.0885 ± 0.0009  0.0946 ± 0.0009
               linear_trend                   0.0880 ± 0.0006  0.0905 ± 0.0006  0.0940 ± 0.0008  0.1048 ± 0.0009
               lstm                           0.0830 ± 0.0006  0.0831 ± 0.0005  0.0836 ± 0.0008  0.0859 ± 0.0009
               persistence                    0.1162 ± 0.0011  0.1168 ± 0.0011  0.1175 ± 0.0010  0.1226 ± 0.0009
FD003   all    hankel_dmd_global_per_dataset  0.0503 ± 0.0013  0.0508 ± 0.0016  0.0518 ± 0.0014  0.0556 ± 0.0015
               hankel_dmd_local               0.0525 ± 0.0014  0.0526 ± 0.0016  0.0546 ± 0.0014  0.0610 ± 0.0018
               linear_trend                   0.0525 ± 0.0014  0.0541 ± 0.0015  0.0565 ± 0.0017  0.0637 ± 0.0017
               lstm                           0.0501 ± 0.0013  0.0501 ± 0.0015  0.0504 ± 0.0014  0.0520 ± 0.0010
               persistence                    0.0691 ± 0.0018  0.0699 ± 0.0014  0.0710 ± 0.0017  0.0773 ± 0.0019
FD004   all    hankel_dmd_global_per_dataset  0.0835 ± 0.0006  0.0842 ± 0.0005  0.0853 ± 0.0007  0.0888 ± 0.0008
               hankel_dmd_local               0.0881 ± 0.0005  0.0875 ± 0.0005  0.0889 ± 0.0008  0.0950 ± 0.0008
               linear_trend                   0.0880 ± 0.0006  0.0907 ± 0.0005  0.0947 ± 0.0009  0.1050 ± 0.0011
               lstm                           0.0829 ± 0.0006  0.0832 ± 0.0004  0.0837 ± 0.0006  0.0857 ± 0.0007
               persistence                    0.1161 ± 0.0006  0.1165 ± 0.0007  0.1179 ± 0.0010  0.1230 ± 0.0010
```

### Per Source (`train_full` = full run-to-failure vs `test_truncated`)
```text
horizon                                                            1                5                10               20
dataset source         model                                                                                            
unified test_truncated hankel_dmd_global_per_dataset  0.0728 ± 0.0010  0.0730 ± 0.0008  0.0736 ± 0.0013  0.0759 ± 0.0010
                       hankel_dmd_local               0.0764 ± 0.0009  0.0754 ± 0.0008  0.0761 ± 0.0014  0.0798 ± 0.0012
                       linear_trend                   0.0767 ± 0.0010  0.0788 ± 0.0007  0.0818 ± 0.0015  0.0902 ± 0.0015
                       lstm                           0.0724 ± 0.0010  0.0723 ± 0.0008  0.0726 ± 0.0013  0.0739 ± 0.0010
                       persistence                    0.1011 ± 0.0014  0.1014 ± 0.0010  0.1020 ± 0.0016  0.1043 ± 0.0011
        train_full     hankel_dmd_global_per_dataset  0.0743 ± 0.0004  0.0751 ± 0.0004  0.0764 ± 0.0005  0.0811 ± 0.0007
                       hankel_dmd_local               0.0786 ± 0.0004  0.0786 ± 0.0004  0.0809 ± 0.0005  0.0896 ± 0.0006
                       linear_trend                   0.0782 ± 0.0004  0.0806 ± 0.0004  0.0843 ± 0.0004  0.0948 ± 0.0005
                       lstm                           0.0739 ± 0.0004  0.0742 ± 0.0003  0.0749 ± 0.0004  0.0775 ± 0.0005
                       persistence                    0.1032 ± 0.0007  0.1040 ± 0.0006  0.1056 ± 0.0007  0.1136 ± 0.0008
```

### Full-Run-Only Per Dataset (`source = train_full`, truncated excluded)
```text
horizon                                                        1                5                10               20
dataset source     model                                                                                            
FD001   train_full hankel_dmd_global_per_dataset  0.0485 ± 0.0003  0.0491 ± 0.0003  0.0503 ± 0.0003  0.0548 ± 0.0008
                   hankel_dmd_local               0.0514 ± 0.0003  0.0524 ± 0.0003  0.0555 ± 0.0004  0.0659 ± 0.0007
                   linear_trend                   0.0508 ± 0.0003  0.0522 ± 0.0004  0.0547 ± 0.0006  0.0623 ± 0.0007
                   lstm                           0.0485 ± 0.0004  0.0486 ± 0.0004  0.0491 ± 0.0004  0.0513 ± 0.0005
                   persistence                    0.0673 ± 0.0005  0.0677 ± 0.0003  0.0698 ± 0.0006  0.0785 ± 0.0007
FD002   train_full hankel_dmd_global_per_dataset  0.0836 ± 0.0007  0.0844 ± 0.0007  0.0857 ± 0.0008  0.0903 ± 0.0011
                   hankel_dmd_local               0.0886 ± 0.0008  0.0881 ± 0.0007  0.0902 ± 0.0008  0.0984 ± 0.0009
                   linear_trend                   0.0881 ± 0.0007  0.0908 ± 0.0007  0.0949 ± 0.0007  0.1065 ± 0.0007
                   lstm                           0.0831 ± 0.0007  0.0836 ± 0.0006  0.0844 ± 0.0007  0.0873 ± 0.0008
                   persistence                    0.1165 ± 0.0011  0.1170 ± 0.0008  0.1185 ± 0.0011  0.1260 ± 0.0011
FD003   train_full hankel_dmd_global_per_dataset  0.0502 ± 0.0011  0.0511 ± 0.0010  0.0524 ± 0.0010  0.0575 ± 0.0013
                   hankel_dmd_local               0.0528 ± 0.0012  0.0535 ± 0.0009  0.0562 ± 0.0009  0.0653 ± 0.0016
                   linear_trend                   0.0524 ± 0.0012  0.0541 ± 0.0012  0.0567 ± 0.0012  0.0650 ± 0.0013
                   lstm                           0.0500 ± 0.0012  0.0502 ± 0.0011  0.0505 ± 0.0011  0.0526 ± 0.0008
                   persistence                    0.0692 ± 0.0017  0.0699 ± 0.0014  0.0719 ± 0.0012  0.0814 ± 0.0017
FD004   train_full hankel_dmd_global_per_dataset  0.0845 ± 0.0005  0.0853 ± 0.0006  0.0866 ± 0.0006  0.0913 ± 0.0007
                   hankel_dmd_local               0.0894 ± 0.0006  0.0892 ± 0.0007  0.0912 ± 0.0006  0.0994 ± 0.0004
                   linear_trend                   0.0890 ± 0.0006  0.0917 ± 0.0007  0.0959 ± 0.0008  0.1074 ± 0.0010
                   lstm                           0.0839 ± 0.0005  0.0842 ± 0.0005  0.0849 ± 0.0004  0.0876 ± 0.0004
                   persistence                    0.1172 ± 0.0008  0.1184 ± 0.0009  0.1197 ± 0.0008  0.1274 ± 0.0006
```

## 4. Original-Scale Errors (`rmse_orig_scale`, `mae_orig_scale`) and `mape`

```text
horizon                                                    1                5                10               20
dataset source model                                                                                            
unified all    hankel_dmd_global_per_dataset  1.5715 ± 0.0130  1.6095 ± 0.0136  1.6787 ± 0.0133  1.9112 ± 0.0210
               hankel_dmd_local               1.6335 ± 0.0157  1.6541 ± 0.0189  1.7419 ± 0.0256  2.0454 ± 0.0477
               linear_trend                   1.6152 ± 0.0158  1.6669 ± 0.0166  1.7493 ± 0.0206  2.0189 ± 0.0328
               lstm                           1.5476 ± 0.0164  1.5560 ± 0.0208  1.5787 ± 0.0221  1.6852 ± 0.0263
               persistence                    2.1474 ± 0.0181  2.1709 ± 0.0174  2.2330 ± 0.0178  2.5274 ± 0.0402

horizon                                                    1                5                10               20
dataset source model                                                                                            
unified all    hankel_dmd_global_per_dataset  1.2570 ± 0.0094  1.2863 ± 0.0095  1.3436 ± 0.0095  1.5366 ± 0.0128
               hankel_dmd_local               1.3055 ± 0.0125  1.3202 ± 0.0146  1.3869 ± 0.0190  1.6158 ± 0.0347
               linear_trend                   1.2909 ± 0.0114  1.3324 ± 0.0119  1.4004 ± 0.0153  1.6087 ± 0.0241
               lstm                           1.2380 ± 0.0114  1.2438 ± 0.0141  1.2623 ± 0.0162  1.3444 ± 0.0192
               persistence                    1.7081 ± 0.0127  1.7259 ± 0.0129  1.7703 ± 0.0137  1.9885 ± 0.0289

horizon                                                     1                 5                 10                20
dataset source model                                                                                                
unified all    hankel_dmd_global_per_dataset  15.8539 ± 0.2915  15.9058 ± 0.2635  16.0972 ± 0.2750  16.8793 ± 0.2888
               hankel_dmd_local               16.6920 ± 0.2893  16.4776 ± 0.2604  16.7121 ± 0.3027  17.9206 ± 0.3031
               linear_trend                   16.6545 ± 0.2858  17.0942 ± 0.2551  17.7775 ± 0.3022  19.7545 ± 0.3614
               lstm                           15.8357 ± 0.2996  15.7715 ± 0.3288  15.8097 ± 0.3907  16.2342 ± 0.3952
               persistence                    21.3054 ± 0.3888  21.2885 ± 0.3242  21.3018 ± 0.3656  22.0312 ± 0.3589
```

## 5. Legacy FD001-Only Protocol (Secondary, 100 Full Engines, Seeds 42..404)

```text
metric                                    rmse         rmse_cum             rmse         rmse_cum
horizon                                     1                1                20               20
model                                                                                            
hankel_dmd_global_per_dataset  0.0645 ± 0.0003  0.0645 ± 0.0003  0.0725 ± 0.0003  0.0675 ± 0.0003
hankel_dmd_local               0.0682 ± 0.0003  0.0682 ± 0.0003  0.0877 ± 0.0021  0.0753 ± 0.0010
linear_trend                   0.0675 ± 0.0003  0.0675 ± 0.0003  0.0836 ± 0.0013  0.0740 ± 0.0005
lstm                           0.0645 ± 0.0002  0.0645 ± 0.0002  0.0703 ± 0.0008  0.0665 ± 0.0004
persistence                    0.0895 ± 0.0006  0.0895 ± 0.0006  0.1049 ± 0.0018  0.0946 ± 0.0007
```

## 6. Per-Sensor Horizon `h=20` Normalized RMSE & Compute / Memory Summary

```text
sensor                         sensor_11  sensor_13  sensor_14  sensor_15  sensor_17  sensor_2  sensor_20  sensor_21  sensor_3  sensor_4  sensor_8  sensor_9
model                                                                                                                                                       
hankel_dmd_global_per_dataset     0.0695     0.1189     0.0322     0.0556     0.0838    0.0900     0.0872     0.0887    0.0885    0.0768    0.1182    0.0341
hankel_dmd_local                  0.0778     0.1238     0.0345     0.0648     0.0889    0.0949     0.0982     0.0996    0.0932    0.0837    0.1232    0.0373
linear_trend                      0.0789     0.1452     0.0292     0.0637     0.1017    0.1083     0.1038     0.1060    0.1076    0.0896    0.1443    0.0331
lstm                              0.0656     0.1176     0.0255     0.0532     0.0821    0.0887     0.0848     0.0864    0.0870    0.0736    0.1170    0.0281
persistence                       0.0981     0.1652     0.0388     0.0767     0.1191    0.1266     0.1204     0.1223    0.1263    0.1089    0.1644    0.0433

                        model  n_trainable_params  fit_time_sec_mean  fit_time_sec_std  predict_time_per_1k_sec_mean  predict_time_per_1k_sec_std  fit_peak_memory_mb_mean  predict_peak_memory_mb_mean
hankel_dmd_global_per_dataset                   0            0.67779           0.03572                       0.03468                      0.00061                457.77757                     48.14188
             hankel_dmd_local                   0            0.00000           0.00000                       0.11953                      0.00528                  0.00000                    262.83472
                 linear_trend                   0            0.00000           0.00000                       0.00382                      0.00008                  0.00000                     27.06446
                         lstm              103664           78.61066          11.09240                       0.01447                      0.00223                812.10869                      7.50072
                  persistence                   0            0.00000           0.00000                       0.00048                      0.00001                  0.00000                      7.50044
```

## 7. Paired Wilcoxon Signed-Rank Statistics (Seed-Averaged Per-Engine RMSE)

> **WARNING: Seeds 0-4 share overlapping engines from the same 1,416-engine pool (correlated splits); per-seed tests and seed-averaged statistics are not independent.**

```text
                           comparison  horizon  n_engines  lstm_wins  dmd_wins  ties diff_fmt      p_fmt  rank_biserial_r  effect_size_r
lstm_vs_hankel_dmd_global_per_dataset        1        740        628       112     0 -0.00041  7.723e-84          -0.8232         0.7132
             lstm_vs_hankel_dmd_local        1        740        736         4     0 -0.00444 1.947e-121          -0.9944         0.8614
lstm_vs_hankel_dmd_global_per_dataset        5        740        674        66     0 -0.00079 2.725e-108          -0.9381         0.8127
             lstm_vs_hankel_dmd_local        5        740        734         6     0 -0.00381 4.331e-122          -0.9971         0.8638
lstm_vs_hankel_dmd_global_per_dataset       10        740        695        45     0 -0.00131 1.522e-113          -0.9610         0.8325
             lstm_vs_hankel_dmd_local       10        740        734         6     0 -0.00493 1.125e-121          -0.9954         0.8623
lstm_vs_hankel_dmd_global_per_dataset       20        740        697        43     0 -0.00284 8.217e-116          -0.9707         0.8409
             lstm_vs_hankel_dmd_local       20        740        734         6     0 -0.00925 1.652e-122          -0.9988         0.8653
```

## 8. Where Each Model Wins or Loses (Observed From Saved Tables)

- **Overall Forecast Accuracy:** `LSTM` achieves the lowest unified test error at every horizon (`h=1`: `0.0732` vs Global DMD `0.0736` / Local DMD `0.0776`; `h=20`: `0.0758` vs Global `0.0786` / Local `0.0850`; `rmse_cum20`: `0.0741` vs Global `0.0755`). On `orig_scale` `h=20`, LSTM improves over Global DMD by `-11.8%` (`1.6852` vs `1.9112`).
- **Per-Engine & Horizon Pattern:** At `h=1`, LSTM and Global DMD are separated by only `-0.00041` normalized RMSE (LSTM still leads on `628 / 740 = 84.9%` unique engines); the gap widens steadily by `h=20` (`697 / 740 = 94.2%` vs Global DMD; `734 / 740 = 99.2%` vs Local DMD).
- **Per-Dataset & Per-Source Pattern:** LSTM ranks #1 across all subsets (`FD001`–`FD004`), both sources (`train_full` and `test_truncated`), and Legacy `FD001`. Note that on `train_full` `FD001` (`h=20`: `0.0659` vs `0.0623`), `train_full` `FD003` (`h=20`: `0.0653` vs `0.0650`), and Legacy `FD001` (`h=20`: `0.0877` vs `0.0836`), **Local Hankel-DMD loses to `LinearTrend (k=30)`**, whereas on multi-condition `FD002`/`FD004` Local DMD clearly beats `LinearTrend`.
- **Per-Sensor Pattern (`h=20`):** LSTM leads on all 12 sensors; Global DMD ranks #2 on 10/12 sensors but loses to `LinearTrend` on smooth drift channels `sensor_9` (`0.0341` vs `0.0331`) and `sensor_14` (`0.0322` vs `0.0292`).
- **Compute vs Accuracy Trade-Off:** Global Hankel-DMD fits in `0.68s` (`0` trainable gradient parameters, CPU NumPy) vs `78.61s` (`103,664` params, RTX 5050 GPU) for LSTM, while batched GPU LSTM predicts in `14.47 ms/1k` vs `34.68 ms/1k` (Global DMD CPU) and `119.53 ms/1k` (Local DMD CPU).

## 9. Scientific Caveats

1. **Simulated Benchmark Data:** NASA C-MAPSS (`FD001`–`FD004`) trajectories originate from a thermo-mechanical simulator rather than field telemetry.
2. **Seed Overlap & Correlated Samples:** Unified seeds `0–4` partition the same `1,416` engines (`~213` held-out test engines per seed, fewer after `< 50`-cycle filtering); paired seeds share overlapping test engines, so p-values across seeds or aggregated over unique test engines should be treated as descriptive non-parametric comparisons rather than independent p-value replicates.
3. **Truncated Engine Sampling Bias:** Truncated engines (`test_truncated`) end at non-zero Remaining Useful Life and have shorter observed durations (`< 50` cycle engines are excluded), so they contribute mostly early- and mid-life windows rather than late-life rapid degradation windows.
4. **Global DMD Dataset-Identity Assumption:** The frozen best Global Hankel-DMD model uses `global_scope=per_dataset`, assuming the operating subset (`FD001`–`FD004`) is known at inference time.
5. **Hardware Timing Asymmetry:** LSTM training/inference runs on CUDA (`NVIDIA GeForce RTX 5050 Laptop GPU`) while Hankel-DMD and baselines execute in CPU NumPy (`fit` vs batched `predict` trade-offs reflect this device difference).
6. **MAPE Instability Near Zero:** Min-max normalized signals frequently fall below `mape_eps = 0.05` (triggering point exclusions), making normalized MAPE unreliable compared to normalized and original-scale RMSE/MAE.

## 10. Figures

- `horizon`: `core_test_horizon.png`
- `overlays`: `core_test_forecast_overlays.png`
- `runtime`: `core_test_runtime_bars.png`
- `heatmap`: `core_test_sensor_heatmap.png`

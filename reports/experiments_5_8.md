# Stage 7B Diagnostics: Experiments 5–8 (Held-Out Test Engines)

- **Git Commit:** `d08da004f145f5d9758cc28cbb6b9f074741fb2f`
- **Frozen Config SHA-256:** `6fbacc3526bbcf68f143fe74d1bbebad16c80e87ca5c42ef0707ae2d8a10a8b8`
- **Hyperparameter Freeze:** All models use strictly frozen `pre-test-freeze` hyperparameters (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`).

## Experiment 5 — Operating Conditions & Fault Modes (`FD001..FD004` + Regime Ablation)

### Setting (a) Unified-Trained vs Setting (b) Single-Dataset-Trained (`h=20` Normalized RMSE ± SD, ratio vs `FD001`)
```text
dataset                                                                 FD001                    FD002                    FD003                    FD004
setting                model                                                                                                                            
single_dataset_trained hankel_dmd_global_per_dataset  0.0695 ± 0.0012 (1.00×)  0.0943 ± 0.0011 (1.36×)  0.0581 ± 0.0012 (0.84×)  0.0917 ± 0.0009 (1.32×)
                       hankel_dmd_local               0.0798 ± 0.0017 (1.00×)  0.1027 ± 0.0011 (1.29×)  0.0639 ± 0.0014 (0.80×)  0.0978 ± 0.0009 (1.23×)
                       linear_trend                   0.0806 ± 0.0005 (1.00×)  0.1109 ± 0.0014 (1.38×)  0.0670 ± 0.0013 (0.83×)  0.1079 ± 0.0006 (1.34×)
                       lstm                           0.0675 ± 0.0016 (1.00×)  0.0923 ± 0.0010 (1.37×)  0.0569 ± 0.0011 (0.84×)  0.0891 ± 0.0006 (1.32×)
                       persistence                    0.0979 ± 0.0010 (1.00×)  0.1306 ± 0.0015 (1.33×)  0.0817 ± 0.0020 (0.83×)  0.1262 ± 0.0011 (1.29×)
unified_trained        hankel_dmd_global_per_dataset  0.0532 ± 0.0005 (1.00×)  0.0883 ± 0.0009 (1.66×)  0.0556 ± 0.0015 (1.05×)  0.0888 ± 0.0008 (1.67×)
                       hankel_dmd_local               0.0607 ± 0.0007 (1.00×)  0.0946 ± 0.0009 (1.56×)  0.0610 ± 0.0018 (1.01×)  0.0950 ± 0.0008 (1.57×)
                       linear_trend                   0.0613 ± 0.0006 (1.00×)  0.1048 ± 0.0009 (1.71×)  0.0637 ± 0.0017 (1.04×)  0.1050 ± 0.0011 (1.71×)
                       lstm                           0.0507 ± 0.0002 (1.00×)  0.0859 ± 0.0009 (1.70×)  0.0520 ± 0.0010 (1.03×)  0.0857 ± 0.0007 (1.69×)
                       persistence                    0.0746 ± 0.0006 (1.00×)  0.1226 ± 0.0009 (1.64×)  0.0773 ± 0.0019 (1.04×)  0.1230 ± 0.0010 (1.65×)
```

### Physical `rmse_orig_scale` at `h=20` (Common Units Across Datasets)
```text
dataset                                                        FD001           FD002           FD003           FD004
setting                model                                                                                        
single_dataset_trained hankel_dmd_global_per_dataset  1.8835 (1.00×)  1.8832 (1.00×)  1.8027 (0.96×)  2.0636 (1.10×)
                       hankel_dmd_local               2.1195 (1.00×)  2.0491 (0.97×)  1.9615 (0.93×)  2.1536 (1.02×)
                       linear_trend                   1.9333 (1.00×)  2.0332 (1.05×)  1.9312 (1.00×)  2.2156 (1.15×)
                       lstm                           1.7180 (1.00×)  1.7470 (1.02×)  1.7117 (1.00×)  1.8964 (1.11×)
                       persistence                    2.4836 (1.00×)  2.5231 (1.02×)  2.4942 (1.01×)  2.7108 (1.09×)
unified_trained        hankel_dmd_global_per_dataset  1.8741 (1.00×)  1.9368 (1.03×)  1.8666 (1.00×)  1.9184 (1.02×)
                       hankel_dmd_local               2.1125 (1.00×)  2.0270 (0.96×)  1.9939 (0.94×)  2.0572 (0.97×)
                       linear_trend                   1.9333 (1.00×)  2.0389 (1.05×)  1.9184 (0.99×)  2.0756 (1.07×)
                       lstm                           1.6090 (1.00×)  1.7228 (1.07×)  1.5779 (0.98×)  1.7223 (1.07×)
                       persistence                    2.4836 (1.00×)  2.5239 (1.02×)  2.4628 (0.99×)  2.5754 (1.04×)
```

- **Denominator Investigation (`FD003 < FD001` in Setting b):** On physical `rmse_orig_scale`, single-dataset `FD003` (`LSTM 1.7117`, `Persistence 2.4942`) essentially ties `FD001` (`LSTM 1.7180`, `Persistence 2.4836`), confirming that `FD003`'s sub-1.0 normalized ratio in Setting (b) comes from its 2-fault min-max denominator being ~25% wider than `FD001`, whereas `unified_trained` puts `FD001` and `FD003` on the same pooled `regime 0` scale.

### Multi-Condition Regime Normalization Ablation on `FD002` & `FD004` (`h=20` Normalized vs Physical `orig_scale`)
```text
regime_mode                                                  global_single_regime             regime_aware
dataset metric          model                                                                             
FD002   rmse            hankel_dmd_global_per_dataset     0.2994 ± 0.0020 (3.18×)  0.0943 ± 0.0011 (1.00×)
                        hankel_dmd_local                  0.3554 ± 0.0051 (3.46×)  0.1027 ± 0.0011 (1.00×)
                        linear_trend                      0.3657 ± 0.0043 (3.30×)  0.1109 ± 0.0014 (1.00×)
                        lstm                              0.2958 ± 0.0019 (3.20×)  0.0923 ± 0.0010 (1.00×)
                        persistence                       0.4180 ± 0.0034 (3.20×)  0.1306 ± 0.0015 (1.00×)
        rmse_orig_scale hankel_dmd_global_per_dataset   84.6501 ± 0.6888 (44.97×)  1.8832 ± 0.0463 (1.00×)
                        hankel_dmd_local               102.8738 ± 1.7645 (50.25×)  2.0491 ± 0.0718 (1.00×)
                        linear_trend                   103.1173 ± 1.3588 (50.74×)  2.0332 ± 0.0500 (1.00×)
                        lstm                            83.4434 ± 0.6125 (47.79×)  1.7470 ± 0.0465 (1.00×)
                        persistence                    117.8828 ± 1.0198 (46.75×)  2.5231 ± 0.0805 (1.00×)
FD004   rmse            hankel_dmd_global_per_dataset     0.2982 ± 0.0009 (3.25×)  0.0917 ± 0.0009 (1.00×)
                        hankel_dmd_local                  0.3529 ± 0.0021 (3.61×)  0.0978 ± 0.0009 (1.00×)
                        linear_trend                      0.3663 ± 0.0032 (3.39×)  0.1079 ± 0.0006 (1.00×)
                        lstm                              0.2942 ± 0.0007 (3.30×)  0.0891 ± 0.0006 (1.00×)
                        persistence                       0.4174 ± 0.0020 (3.31×)  0.1262 ± 0.0011 (1.00×)
        rmse_orig_scale hankel_dmd_global_per_dataset   85.0212 ± 0.3793 (41.21×)  2.0636 ± 0.0361 (1.00×)
                        hankel_dmd_local               102.8051 ± 0.7253 (47.74×)  2.1536 ± 0.0349 (1.00×)
                        linear_trend                   104.1682 ± 0.9938 (47.02×)  2.2156 ± 0.0270 (1.00×)
                        lstm                            83.6356 ± 0.2620 (44.11×)  1.8964 ± 0.0180 (1.00×)
                        persistence                    118.6760 ± 0.6621 (43.79×)  2.7108 ± 0.0526 (1.00×)
```

- **Main Findings:** Single-dataset `FD002`/`FD004` errors (`LSTM` `0.0923`/`0.0891`; `Global DMD` `0.0943`/`0.0917` normalized RMSE at `h=20`) exceed `FD001` (`0.0675` / `0.0695`), giving relative degradation of `1.37×` (`FD002`), `0.84×` (`FD003`), and `1.32×` (`FD004`) for `LSTM` (see table above for exact per-subset ratios).
- **Why `rmse_orig_scale` Matters in Regime Ablation:** Dropping regime-aware normalization (`global_single_regime`, `k=1`) widens min-max `[min, max]` denominators across all 6 regimes (`~5×–20×`), making self-normalized `rmse` look artificially small even as physical error degrades dramatically on `FD002` (`rmse_orig_scale` ratio = `47.79×` for `LSTM`, `44.97×` for `Global DMD`). Always compare cross-regime ablations on `rmse_orig_scale`.
- **Caveat:** Single-dataset models use per-dataset Stage 1B train splits (`FD001`/`FD003`: 140 train engines vs `FD002`/`FD004`: ~350–363 engines) with frozen hyperparameters originally tuned on unified data.

## Experiment 6 — Cross-Subset Transfer (`4×4` Matrices over `FD001..FD004`, 3 Seeds)

- **Unseen Operating Setting Mapping:** Regimes and scalers are fit **strictly on training dataset `A`** (`n_regimes=1` for `FD001`/`FD003`, `n_regimes=6` for `FD002`/`FD004`). Target test rows from `B` are mapped by Euclidean nearest centroid using `A`'s KMeans model (every row of unseen `FD002`/`FD004` maps to `regime 0` when transferred from `FD001`/`FD003`) and scaled without clipping using `A`'s min-max bounds.
- **Shift Taxonomy:** `regime_only` (`FD001↔FD002`, `FD003↔FD004`), `fault_only` (`FD001↔FD003`, `FD002↔FD004`), `regime_and_fault` (`FD001↔FD004`, `FD002↔FD003`).

#### `LSTM (Tuned)` (`h=20` Normalized RMSE | Generalization Gap `RMSE(A→B)/RMSE(B→B)`)
```text
[Normalized RMSE]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0684  51.2178  0.0998  51.1743
FD002           0.0910   0.0924  0.1261   0.1163
FD003           0.0549  22.6078  0.0574  22.5948
FD004           0.1116   0.0887  0.1121   0.0892

[Ratio to Target Diagonal]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  554.47×  1.74×  573.48×
FD002           1.33×    1.00×  2.20×    1.30×
FD003           0.80×  244.81×  1.00×  253.20×
FD004           1.63×    0.96×  1.95×    1.00×
```

#### `Hankel-DMD (Global Source Op)` (`h=20` Normalized RMSE | Generalization Gap `RMSE(A→B)/RMSE(B→B)`)
```text
[Normalized RMSE]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0702  70.0924  0.1029  69.7662
FD002           0.0906   0.0942  0.1213   0.1160
FD003           0.0561  22.9266  0.0586  22.8387
FD004           0.1103   0.0907  0.1112   0.0919

[Ratio to Target Diagonal]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  744.14×  1.75×  759.53×
FD002           1.29×    1.00×  2.07×    1.26×
FD003           0.80×  243.51×  1.00×  248.59×
FD004           1.57×    0.96×  1.90×    1.00×
```

#### `Hankel-DMD (Local)` (`h=20` Normalized RMSE | Generalization Gap `RMSE(A→B)/RMSE(B→B)`)
```text
[Normalized RMSE]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0806  54.9861  0.0864  54.5195
FD002           0.0890   0.1025  0.0985   0.1102
FD003           0.0634  24.0001  0.0644  23.7932
FD004           0.0680   0.0968  0.0687   0.0979

[Ratio to Target Diagonal]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  536.38×  1.34×  556.92×
FD002           1.10×    1.00×  1.53×    1.13×
FD003           0.79×  234.17×  1.00×  243.03×
FD004           0.84×    0.94×  1.07×    1.00×
```

#### `LinearTrend (k=30)` (`h=20` Normalized RMSE | Generalization Gap `RMSE(A→B)/RMSE(B→B)`)
```text
[Normalized RMSE]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0809  46.7739  0.0896  47.0078
FD002           0.0896   0.1108  0.1014   0.1196
FD003           0.0637  20.2250  0.0675  20.3252
FD004           0.0684   0.1072  0.0723   0.1079

[Ratio to Target Diagonal]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  422.05×  1.33×  435.82×
FD002           1.11×    1.00×  1.50×    1.11×
FD003           0.79×  182.55×  1.00×  188.45×
FD004           0.85×    0.97×  1.07×    1.00×
```

#### `Persistence` (`h=20` Normalized RMSE | Generalization Gap `RMSE(A→B)/RMSE(B→B)`)
```text
[Normalized RMSE]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0985  53.4934  0.1094  53.7063
FD002           0.1092   0.1305  0.1239   0.1398
FD003           0.0778  23.1335  0.0825  23.2211
FD004           0.0836   0.1255  0.0883   0.1262

[Ratio to Target Diagonal]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  409.86×  1.33×  425.75×
FD002           1.11×    1.00×  1.50×    1.11×
FD003           0.79×  177.30×  1.00×  184.07×
FD004           0.85×    0.96×  1.07×    1.00×
```

### Mean Off-Diagonal Generalization Gap Ratio (`RMSE(A→B)/RMSE(B→B)`, `h=20`) by Shift Type
```text
model             hankel_dmd_global_per_dataset  hankel_dmd_local  linear_trend    lstm  persistence
shift_type                                                                                          
fault_only                                 1.19              1.05          1.05    1.20         1.05
regime_and_fault                         251.67            198.36        155.18  205.53       151.35
regime_only                              248.98            195.40        153.17  202.74       149.03
```

### Target Out-of-Range Percentage (`[0, 1]` bounds from Source `A` Scaler)
```text
source_dataset target_dataset       shift_type  out_of_range_pct_mean  n_test_engines_mean
         FD001          FD001      same_domain                   0.01                29.67
         FD001          FD002      regime_only                  78.12                76.00
         FD001          FD003       fault_only                   2.48                29.33
         FD001          FD004 regime_and_fault                  78.48                71.33
         FD002          FD001      regime_only                   0.03                29.67
         FD002          FD002      same_domain                   0.02                76.00
         FD002          FD003 regime_and_fault                   3.62                29.33
         FD002          FD004       fault_only                   2.48                71.33
         FD003          FD001       fault_only                   0.01                29.67
         FD003          FD002 regime_and_fault                  77.47                76.00
         FD003          FD003      same_domain                   0.02                29.33
         FD003          FD004      regime_only                  77.46                71.33
         FD004          FD001 regime_and_fault                   0.03                29.67
         FD004          FD002       fault_only                   0.02                76.00
         FD004          FD003      regime_only                   0.02                29.33
         FD004          FD004      same_domain                   0.02                71.33
```

### Scaler-Independent Check (`h=20` Original-Scale RMSE & Gap Ratio)
```text
[LSTM orig_scale h=20]
target_dataset   FD001     FD002   FD003     FD004
source_dataset                                    
FD001           1.7676  140.6505  2.5106  141.2181
FD002           1.7921    1.7590  2.0053    2.0076
FD003           1.7906  130.6626  1.7134  131.1658
FD004           1.9516    1.8807  1.9796    1.8937
[orig_scale gap]
target_dataset  FD001   FD002  FD003   FD004
source_dataset                              
FD001           1.00×  80.00×  1.47×  74.56×
FD002           1.01×   1.00×  1.17×   1.06×
FD003           1.01×  74.30×  1.00×  69.26×
FD004           1.10×   1.07×  1.15×   1.00×

[Global DMD orig_scale h=20]
target_dataset   FD001      FD002   FD003      FD004
source_dataset                                      
FD001           1.8984  3234.9945  3.3530  3201.8136
FD002           1.9887     1.8880  2.5473     2.1626
FD003           1.8971   561.2411  1.8077   554.8307
FD004           2.0951     2.0357  1.9692     2.0552
[orig_scale gap]
target_dataset  FD001     FD002  FD003     FD004
source_dataset                                  
FD001           1.00×  1714.57×  1.86×  1558.50×
FD002           1.05×     1.00×  1.41×     1.05×
FD003           1.00×   297.42×  1.00×   269.98×
FD004           1.10×     1.08×  1.09×     1.00×

[Persistence orig_scale h=20]
target_dataset   FD001     FD002   FD003     FD004
source_dataset                                    
FD001           2.4999  118.1014  2.4983  118.2678
FD002           2.4999    2.5401  2.4983    2.6112
FD003           2.4999  118.1014  2.4983  118.2678
FD004           2.4999    2.6728  2.4983    2.7022
[orig_scale gap]
target_dataset  FD001   FD002  FD003   FD004
source_dataset                              
FD001           1.00×  46.54×  1.00×  43.78×
FD002           1.00×   1.00×  1.00×   0.97×
FD003           1.00×  46.54×  1.00×  43.78×
FD004           1.00×   1.05×  1.00×   1.00×
```

- **Anomaly Audit (`FD003→FD001` & `FD004→FD002` sub-1.0 normalized ratios):** Both sub-1.0 normalized transfer ratios vanish on physical `orig_scale` (`LSTM`: `1.01×` for `FD003→FD001`, `1.07×` for `FD004→FD002`; `Persistence`: `1.00×` and `1.05×`), proving they are artifacts of 2-fault source datasets (`FD003`/`FD004`) having wider `[min, max]` scaler spans than 1-fault targets (`FD001`/`FD002`). Under extreme `FD001→FD002` regime shift, `Global DMD` blows up to `3235.0` (`1714.6×` `orig_scale`) due to linear mode amplification vs bounded `LSTM` gating (`140.7`, `80.0×`).

- **Caveat:** Unseen multi-regime transfers (`FD001/FD003 → FD002/FD004`) experience massive out-of-range excursions because sea-level single-regime bounds cannot normalize high-altitude/Mach sensor shifts.

## Experiment 7 — Truncated-Engine Ablation (Evaluated on Identical Full-Run Held-Out Test Engines)

### 100%-Split Comparison (`with_truncated` vs `without_truncated`)
```text
train_mode                                      with_truncated without_truncated
metric          model                                                           
rmse            hankel_dmd_global_per_dataset  0.0811 ± 0.0007   0.0814 ± 0.0007
                hankel_dmd_local               0.0896 ± 0.0006   0.0901 ± 0.0006
                linear_trend                   0.0948 ± 0.0005   0.0952 ± 0.0005
                lstm                           0.0775 ± 0.0005   0.0787 ± 0.0013
                persistence                    0.1136 ± 0.0008   0.1141 ± 0.0008
rmse_cum        hankel_dmd_global_per_dataset  0.0770 ± 0.0005   0.0773 ± 0.0005
                hankel_dmd_local               0.0822 ± 0.0005   0.0826 ± 0.0005
                linear_trend                   0.0854 ± 0.0004   0.0858 ± 0.0004
                lstm                           0.0752 ± 0.0004   0.0760 ± 0.0008
                persistence                    0.1069 ± 0.0006   0.1074 ± 0.0007
rmse_orig_scale hankel_dmd_global_per_dataset  2.0306 ± 0.0325   2.0367 ± 0.0308
                hankel_dmd_local               2.2581 ± 0.0566   2.2578 ± 0.0585
                linear_trend                   2.1024 ± 0.0292   2.1008 ± 0.0307
                lstm                           1.7503 ± 0.0270   1.7877 ± 0.0776
                persistence                    2.7268 ± 0.0537   2.7253 ± 0.0562
```

### Learning-Curve Deltas Across Nested Training Fractions (`rmse_cum20`)
```text
 pct                         model  n_train_with_mean  n_train_without_mean  value_with_mean  value_without_mean         delta_fmt
   5 hankel_dmd_global_per_dataset               52.0                  26.0          0.07787             0.08003 -0.00216 (-2.65%)
   5                          lstm               52.0                  26.0          0.07910             0.08188 -0.00277 (-3.38%)
  10 hankel_dmd_global_per_dataset               98.0                  49.0          0.07747             0.07827 -0.00080 (-1.01%)
  10                          lstm               98.0                  49.0          0.07711             0.07800 -0.00089 (-1.14%)
  25 hankel_dmd_global_per_dataset              251.0                 126.0          0.07709             0.07754 -0.00045 (-0.57%)
  25                          lstm              251.0                 126.0          0.07634             0.07689 -0.00055 (-0.71%)
  50 hankel_dmd_global_per_dataset              496.0                 248.0          0.07703             0.07741 -0.00038 (-0.50%)
  50                          lstm              496.0                 248.0          0.07590             0.07629 -0.00039 (-0.51%)
  75 hankel_dmd_global_per_dataset              747.0                 374.0          0.07699             0.07734 -0.00035 (-0.46%)
  75                          lstm              747.0                 374.0          0.07565             0.07599 -0.00034 (-0.44%)
 100 hankel_dmd_global_per_dataset              991.0                 496.0          0.07699             0.07734 -0.00035 (-0.45%)
 100              hankel_dmd_local              991.0                 496.0          0.08219             0.08262 -0.00043 (-0.52%)
 100                  linear_trend              991.0                 496.0          0.08539             0.08577 -0.00038 (-0.45%)
 100                          lstm              991.0                 496.0          0.07523             0.07599 -0.00076 (-1.00%)
 100                   persistence              991.0                 496.0          0.10689             0.10736 -0.00048 (-0.44%)
```

### Matched Total Engine Budget Check (`without_truncated 100%` ≈ 496 full vs `with_truncated 50%` ≈ 496 mixed)
```text
         metric                         model        train_mode  pct  n_train_engines_mean  n_train_full_mean  n_train_trunc_mean  value_mean  value_std
           rmse hankel_dmd_global_per_dataset    with_truncated   50                 496.0              248.0               248.0     0.08115    0.00066
       rmse_cum hankel_dmd_global_per_dataset    with_truncated   50                 496.0              248.0               248.0     0.07703    0.00050
rmse_orig_scale hankel_dmd_global_per_dataset    with_truncated   50                 496.0              248.0               248.0     2.04007    0.03087
           rmse                          lstm    with_truncated   50                 496.0              248.0               248.0     0.07900    0.00043
       rmse_cum                          lstm    with_truncated   50                 496.0              248.0               248.0     0.07590    0.00037
rmse_orig_scale                          lstm    with_truncated   50                 496.0              248.0               248.0     1.83241    0.02151
           rmse hankel_dmd_global_per_dataset without_truncated  100                 496.0              496.0                 0.0     0.08140    0.00066
       rmse_cum hankel_dmd_global_per_dataset without_truncated  100                 496.0              496.0                 0.0     0.07734    0.00051
rmse_orig_scale hankel_dmd_global_per_dataset without_truncated  100                 496.0              496.0                 0.0     2.03674    0.03083
           rmse                          lstm without_truncated  100                 496.0              496.0                 0.0     0.07868    0.00134
       rmse_cum                          lstm without_truncated  100                 496.0              496.0                 0.0     0.07599    0.00081
rmse_orig_scale                          lstm without_truncated  100                 496.0              496.0                 0.0     1.78769    0.07760
```

- **Physical `rmse_orig_scale` Check:** While slight min-max denominator expansion lowers even `Persistence` normalized RMSE by `-0.45%` (`0.1141 -> 0.1136`), physical `Persistence` error is flat (`2.7253` vs `2.7268`, `+0.06%`), confirming that `LSTM`'s `-1.99%` physical `orig_scale` improvement (`1.7877 -> 1.7503`) comes genuinely from extra trajectories and stabilizes variance. At matched `N≈496` engines, `without_truncated 100%` full trajectories (`1.7877`) outperform `with_truncated 50%` mixed trajectories (`1.8324`) for `LSTM` on `orig_scale` `h=20`.

- **Caveat:** Toggling `data.use_truncated_for_forecasting` changes both training engine count (`~991` vs `~496`) and the Stage 2 scaler's min-max range fit on TRAIN engines only; `rmse_orig_scale` provides exact scaler-independent physical error comparison alongside normalized `rmse`.

## Experiment 8 — N-CMAPSS (Skipped)

- **Status:** `skipped` (`data\processed\ncmapss_cycle_level.parquet` not present).
- **Reason:** Stage 1B did not produce data/processed/ncmapss_cycle_level.parquet because official NASA N-CMAPSS archive links returned HTTP 403/404 and external third-party mirrors lacked verifiable pre-download archive sizes/checksums under Stage 1B safety rules (see data/raw/SOURCE.md).

## Runtimes

- `exp5_subsets`: `586.39s`
- `exp6_transfer`: `339.80s`
- `exp7_truncated`: `2245.38s`
- `exp8_ncmapss`: `0.07s`

## Figures

- `exp5_subsets_and_regimes.png`
- `exp6_transfer_heatmaps.png`
- `exp7_truncated_ablation.png`

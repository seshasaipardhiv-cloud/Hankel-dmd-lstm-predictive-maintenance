# Stage 7C Consolidated Report: Experiments 5–8 (Common-Scale & Re-Validated Protocols)

- **Git Commit:** `db631ef97184f3559ed6f79a96657a11f4a9ddeb`
- **Frozen Stage 7C Config SHA-256:** `233b55708fe84603bea1566c3536391d041871718e0e938fa75d44da98ba560b`
- **Hyperparameter Freeze:** All models keep exact `pre-test-freeze` settings (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`).
- **Common-Scale Metric (`rmse_common`):** Original-scale RMSE per sensor divided by that sensor's pooled original-unit standard deviation computed over ALL unified TRAIN-split engines for each seed, then averaged across the 12 sensors with engine-equal weighting.

## Experiment 5 — Operating Conditions & Fault Modes (`rmse_common` Addendum)

### Precondition & Protocol Assumption
- **Regime-aware normalization is a strict precondition for `FD002` and `FD004`:** multi-condition switching across 6 operating regimes introduces physical sensor steps dozens of times larger than degradation drift. In our evaluation, the operating regime of each observed cycle is assumed known at inference, and forecasting targets are formulated in regime-normalized space.

### Cross-Dataset Comparison on `rmse_common` (`h=20`, Ratio vs `FD001`)
```text
dataset                                                                 FD001                    FD002                    FD003                    FD004
setting                model                                                                                                                            
single_dataset_trained hankel_dmd_global_per_dataset  0.0231 ± 0.0003 (1.00×)  0.0236 ± 0.0003 (1.02×)  0.0228 ± 0.0002 (0.98×)  0.0258 ± 0.0004 (1.12×)
                       hankel_dmd_local               0.0262 ± 0.0005 (1.00×)  0.0259 ± 0.0004 (0.99×)  0.0251 ± 0.0005 (0.96×)  0.0278 ± 0.0004 (1.06×)
                       linear_trend                   0.0250 ± 0.0002 (1.00×)  0.0264 ± 0.0003 (1.05×)  0.0251 ± 0.0002 (1.00×)  0.0286 ± 0.0004 (1.14×)
                       lstm                           0.0217 ± 0.0007 (1.00×)  0.0224 ± 0.0003 (1.04×)  0.0220 ± 0.0002 (1.02×)  0.0242 ± 0.0002 (1.12×)
                       persistence                    0.0314 ± 0.0005 (1.00×)  0.0322 ± 0.0005 (1.03×)  0.0315 ± 0.0004 (1.01×)  0.0345 ± 0.0006 (1.10×)
unified_trained        hankel_dmd_global_per_dataset  0.0231 ± 0.0003 (1.00×)  0.0242 ± 0.0002 (1.05×)  0.0232 ± 0.0005 (1.01×)  0.0245 ± 0.0003 (1.06×)
                       hankel_dmd_local               0.0259 ± 0.0006 (1.00×)  0.0260 ± 0.0004 (1.00×)  0.0254 ± 0.0008 (0.98×)  0.0268 ± 0.0003 (1.04×)
                       linear_trend                   0.0250 ± 0.0002 (1.00×)  0.0266 ± 0.0003 (1.06×)  0.0251 ± 0.0004 (1.00×)  0.0273 ± 0.0003 (1.09×)
                       lstm                           0.0208 ± 0.0002 (1.00×)  0.0223 ± 0.0002 (1.07×)  0.0206 ± 0.0002 (0.99×)  0.0225 ± 0.0002 (1.08×)
                       persistence                    0.0314 ± 0.0005 (1.00×)  0.0326 ± 0.0005 (1.04×)  0.0314 ± 0.0007 (1.00×)  0.0334 ± 0.0002 (1.06×)
```

### Within-Dataset Normalized RMSE (`h=20`, Within-Dataset Reference Only)
```text
dataset                                                         FD001            FD002            FD003            FD004
setting                model                                                                                            
single_dataset_trained hankel_dmd_global_per_dataset  0.0695 ± 0.0012  0.0943 ± 0.0011  0.0581 ± 0.0012  0.0917 ± 0.0009
                       hankel_dmd_local               0.0798 ± 0.0017  0.1027 ± 0.0011  0.0639 ± 0.0014  0.0978 ± 0.0009
                       linear_trend                   0.0806 ± 0.0005  0.1109 ± 0.0014  0.0670 ± 0.0013  0.1079 ± 0.0006
                       lstm                           0.0675 ± 0.0016  0.0923 ± 0.0010  0.0569 ± 0.0011  0.0891 ± 0.0006
                       persistence                    0.0979 ± 0.0010  0.1306 ± 0.0015  0.0817 ± 0.0020  0.1262 ± 0.0011
unified_trained        hankel_dmd_global_per_dataset  0.0532 ± 0.0005  0.0883 ± 0.0009  0.0556 ± 0.0015  0.0888 ± 0.0008
                       hankel_dmd_local               0.0607 ± 0.0007  0.0946 ± 0.0009  0.0610 ± 0.0018  0.0950 ± 0.0008
                       linear_trend                   0.0613 ± 0.0006  0.1048 ± 0.0009  0.0637 ± 0.0017  0.1050 ± 0.0011
                       lstm                           0.0507 ± 0.0002  0.0859 ± 0.0009  0.0520 ± 0.0010  0.0857 ± 0.0007
                       persistence                    0.0746 ± 0.0006  0.1226 ± 0.0009  0.0773 ± 0.0019  0.1230 ± 0.0010
```

### Multi-Condition Regime-Normalization Ablation on `FD002` & `FD004` (`h=20`, `rmse_common` & Normalized `rmse`)
```text
regime_mode                                            global_single_regime             regime_aware
dataset metric      model                                                                           
FD002   rmse        hankel_dmd_global_per_dataset   0.2994 ± 0.0020 (3.18×)  0.0943 ± 0.0011 (1.00×)
                    hankel_dmd_local                0.3554 ± 0.0051 (3.46×)  0.1027 ± 0.0011 (1.00×)
                    linear_trend                    0.3657 ± 0.0043 (3.30×)  0.1109 ± 0.0014 (1.00×)
                    lstm                            0.2958 ± 0.0019 (3.20×)  0.0923 ± 0.0010 (1.00×)
                    persistence                     0.4180 ± 0.0034 (3.20×)  0.1306 ± 0.0015 (1.00×)
        rmse_common hankel_dmd_global_per_dataset  0.9527 ± 0.0075 (40.30×)  0.0236 ± 0.0003 (1.00×)
                    hankel_dmd_local               1.1395 ± 0.0173 (44.04×)  0.0259 ± 0.0004 (1.00×)
                    linear_trend                   1.1621 ± 0.0146 (44.10×)  0.0264 ± 0.0003 (1.00×)
                    lstm                           0.9403 ± 0.0071 (41.90×)  0.0224 ± 0.0003 (1.00×)
                    persistence                    1.3282 ± 0.0114 (41.22×)  0.0322 ± 0.0005 (1.00×)
FD004   rmse        hankel_dmd_global_per_dataset   0.2982 ± 0.0009 (3.25×)  0.0917 ± 0.0009 (1.00×)
                    hankel_dmd_local                0.3529 ± 0.0021 (3.61×)  0.0978 ± 0.0009 (1.00×)
                    linear_trend                    0.3663 ± 0.0032 (3.39×)  0.1079 ± 0.0006 (1.00×)
                    lstm                            0.2942 ± 0.0007 (3.30×)  0.0891 ± 0.0006 (1.00×)
                    persistence                     0.4174 ± 0.0020 (3.31×)  0.1262 ± 0.0011 (1.00×)
        rmse_common hankel_dmd_global_per_dataset  0.9565 ± 0.0032 (37.10×)  0.0258 ± 0.0004 (1.00×)
                    hankel_dmd_local               1.1401 ± 0.0069 (41.05×)  0.0278 ± 0.0004 (1.00×)
                    linear_trend                   1.1736 ± 0.0103 (41.08×)  0.0286 ± 0.0004 (1.00×)
                    lstm                           0.9424 ± 0.0024 (38.98×)  0.0242 ± 0.0002 (1.00×)
                    persistence                    1.3369 ± 0.0068 (38.72×)  0.0345 ± 0.0006 (1.00×)
```

## Experiment 6 — Cross-Subset Transfer (`4×4` Matrices over `FD001..FD004`, 3 Seeds)

- **Validity Rule:** A transfer cell `(A -> B)` is marked **VALID** strictly when `< 10.0%` of target test input values fall outside the active scaler's `[0, 1]` range. Cells with `>= 10.0%` out-of-range inputs are marked `invalid: scaler mismatch`, greyed out in heatmaps, saved separately to `results/exp6_invalid_cells_raw.csv`, and excluded from all gap ratios and shift-type summaries.
- **Variant B (`target_train_normalized`) — Target-Statistics Renormalization (Sensitivity Analysis):** In this sensitivity variant, target `B` inputs are rescaled using `B`'s TRAIN operating regimes and per-(regime, sensor) min-max bounds, relative to what source model `A` actually learned (model weights, DMD operators, and source scaler calibration remain tied to `A`). It is **not** a domain-adaptation improvement over Variant A: on the same valid transfer cell `FD003 -> FD001`, the `rmse_common` gap ratio worsens under Variant B (`1.55×` LSTM, `1.85×` Global DMD) compared with Variant A (`1.02×` LSTM, `1.01×` Global DMD).

### Variant A: `source_scaled` (Target Scaled by Source `A`; Invalid Cells >=10% OOR Marked `INVALID`)

#### `LSTM (Tuned)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0221  INVALID  0.0309  INVALID
FD002           0.0229   0.0225  0.0279   0.0283
FD003           0.0225  INVALID  0.0220  INVALID
FD004           0.0244   0.0239  0.0247   0.0241

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  INVALID  1.41×  INVALID
FD002           1.04×    1.00×  1.27×    1.17×
FD003           1.02×  INVALID  1.00×  INVALID
FD004           1.11×    1.06×  1.12×    1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0684  INVALID  0.0998  INVALID
FD002           0.0910   0.0924  0.1261   0.1163
FD003           0.0549  INVALID  0.0574  INVALID
FD004           0.1116   0.0887  0.1121   0.0892
```

#### `Hankel-DMD (Global Source Op)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0233  INVALID  0.0370  INVALID
FD002           0.0244   0.0237  0.0315   0.0295
FD003           0.0234  INVALID  0.0228  INVALID
FD004           0.0253   0.0253  0.0245   0.0257

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  INVALID  1.63×  INVALID
FD002           1.05×    1.00×  1.38×    1.15×
FD003           1.01×  INVALID  1.00×  INVALID
FD004           1.09×    1.07×  1.07×    1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0702  INVALID  0.1029  INVALID
FD002           0.0906   0.0942  0.1213   0.1160
FD003           0.0561  INVALID  0.0586  INVALID
FD004           0.1103   0.0907  0.1112   0.0919
```

#### `Hankel-DMD (Local)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0264  INVALID  0.0248  INVALID
FD002           0.0264   0.0259  0.0250   0.0268
FD003           0.0261  INVALID  0.0250  INVALID
FD004           0.0259   0.0270  0.0248   0.0277

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  INVALID  0.99×  INVALID
FD002           1.00×    1.00×  1.00×    0.97×
FD003           0.99×  INVALID  1.00×  INVALID
FD004           0.98×    1.04×  0.99×    1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0806  INVALID  0.0864  INVALID
FD002           0.0890   0.1025  0.0985   0.1102
FD003           0.0634  INVALID  0.0644  INVALID
FD004           0.0680   0.0968  0.0687   0.0979
```

#### `LinearTrend (k=30)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0251  INVALID  0.0251  INVALID
FD002           0.0251   0.0265  0.0251   0.0275
FD003           0.0251  INVALID  0.0251  INVALID
FD004           0.0251   0.0279  0.0251   0.0284

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  INVALID  1.00×  INVALID
FD002           1.00×    1.00×  1.00×    0.97×
FD003           1.00×  INVALID  1.00×  INVALID
FD004           1.00×    1.05×  1.00×    1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0809  INVALID  0.0896  INVALID
FD002           0.0896   0.1108  0.1014   0.1196
FD003           0.0637  INVALID  0.0675  INVALID
FD004           0.0684   0.1072  0.0723   0.1079
```

#### `Persistence` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0315  INVALID  0.0316  INVALID
FD002           0.0315   0.0323  0.0316   0.0335
FD003           0.0315  INVALID  0.0316  INVALID
FD004           0.0315   0.0339  0.0316   0.0344

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001    FD002  FD003    FD004
source_dataset                                
FD001           1.00×  INVALID  1.00×  INVALID
FD002           1.00×    1.00×  1.00×    0.97×
FD003           1.00×  INVALID  1.00×  INVALID
FD004           1.00×    1.05×  1.00×    1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001    FD002   FD003    FD004
source_dataset                                  
FD001           0.0985  INVALID  0.1094  INVALID
FD002           0.1092   0.1305  0.1239   0.1398
FD003           0.0778  INVALID  0.0825  INVALID
FD004           0.0836   0.1255  0.0883   0.1262
```

### Variant B: `target_train_normalized` — Target-Statistics Renormalization (Sensitivity Analysis)

#### `LSTM (Tuned)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0221  0.0267  0.0585  0.0367
FD002           0.0234  0.0225  0.0341  0.0343
FD003           0.0342  0.0321  0.0220  0.0312
FD004           0.0295  0.0295  0.0247  0.0241

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001  FD002  FD003  FD004
source_dataset                            
FD001           1.00×  1.19×  2.66×  1.52×
FD002           1.06×  1.00×  1.55×  1.42×
FD003           1.55×  1.43×  1.00×  1.29×
FD004           1.33×  1.31×  1.12×  1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0684  0.1017  0.1483  0.1188
FD002           0.0799  0.0924  0.1463  0.1147
FD003           0.1283  0.1448  0.0574  0.1214
FD004           0.0920  0.1112  0.1177  0.0892
```

#### `Hankel-DMD (Global Source Op)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0233  0.0277  0.0670  0.0387
FD002           0.0254  0.0237  0.0385  0.0354
FD003           0.0431  0.0430  0.0228  0.0393
FD004           0.0267  0.0258  0.0274  0.0257

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001  FD002  FD003  FD004
source_dataset                            
FD001           1.00×  1.17×  2.94×  1.50×
FD002           1.09×  1.00×  1.69×  1.38×
FD003           1.85×  1.82×  1.00×  1.53×
FD004           1.15×  1.09×  1.20×  1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0702  0.1023  0.1445  0.1223
FD002           0.0812  0.0942  0.1475  0.1160
FD003           0.1221  0.1415  0.0586  0.1151
FD004           0.0920  0.1063  0.1198  0.0919
```

#### `Hankel-DMD (Local)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0264  0.0259  0.0250  0.0277
FD002           0.0264  0.0259  0.0250  0.0277
FD003           0.0264  0.0259  0.0250  0.0277
FD004           0.0264  0.0259  0.0250  0.0277

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001  FD002  FD003  FD004
source_dataset                            
FD001           1.00×  1.00×  1.00×  1.00×
FD002           1.00×  1.00×  1.00×  1.00×
FD003           1.00×  1.00×  1.00×  1.00×
FD004           1.00×  1.00×  1.00×  1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0806  0.1025  0.0644  0.0979
FD002           0.0806  0.1025  0.0644  0.0979
FD003           0.0806  0.1025  0.0644  0.0979
FD004           0.0806  0.1025  0.0644  0.0979
```

#### `LinearTrend (k=30)` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0251  0.0265  0.0251  0.0284
FD002           0.0251  0.0265  0.0251  0.0284
FD003           0.0251  0.0265  0.0251  0.0284
FD004           0.0251  0.0265  0.0251  0.0284

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001  FD002  FD003  FD004
source_dataset                            
FD001           1.00×  1.00×  1.00×  1.00×
FD002           1.00×  1.00×  1.00×  1.00×
FD003           1.00×  1.00×  1.00×  1.00×
FD004           1.00×  1.00×  1.00×  1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0809  0.1108  0.0675  0.1079
FD002           0.0809  0.1108  0.0675  0.1079
FD003           0.0809  0.1108  0.0675  0.1079
FD004           0.0809  0.1108  0.0675  0.1079
```

#### `Persistence` (`h=20`)
```text
[rmse_common (shared scale)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0315  0.0323  0.0316  0.0344
FD002           0.0315  0.0323  0.0316  0.0344
FD003           0.0315  0.0323  0.0316  0.0344
FD004           0.0315  0.0323  0.0316  0.0344

[Gap Ratio vs B->B (rmse_common)]
target_dataset  FD001  FD002  FD003  FD004
source_dataset                            
FD001           1.00×  1.00×  1.00×  1.00×
FD002           1.00×  1.00×  1.00×  1.00×
FD003           1.00×  1.00×  1.00×  1.00×
FD004           1.00×  1.00×  1.00×  1.00×

[Normalized RMSE (within-variant ref)]
target_dataset   FD001   FD002   FD003   FD004
source_dataset                                
FD001           0.0985  0.1305  0.0825  0.1262
FD002           0.0985  0.1305  0.0825  0.1262
FD003           0.0985  0.1305  0.0825  0.1262
FD004           0.0985  0.1305  0.0825  0.1262
```

### Variant A (`source_scaled`) Shift-Type Summary (Valid Off-Diagonal Cells Only — `rmse_common` Gap Ratio Mean ± SD, `n_valid / n_total`)
- **Important Coverage Caveat:** Under `source_scaled`, `regime_only` (`FD002->FD001`, `FD004->FD003`) and `regime_and_fault` (`FD002->FD003`, `FD004->FD001`) contain **only** `multi-regime -> single-regime` pairs (`0/2` valid `single-regime -> multi-regime` cells pass the `< 10%` out-of-range gate).
```text
model                                              valid_cell_directions hankel_dmd_global_per_dataset      hankel_dmd_local          linear_trend                  lstm           persistence
shift_type                                                                                                                                                                                    
fault_only        FD001->FD003, FD002->FD004, FD003->FD001, FD004->FD002          1.212× ± 0.282 (4/4)  0.996× ± 0.032 (4/4)  1.006× ± 0.035 (4/4)  1.164× ± 0.174 (4/4)  1.005× ± 0.032 (4/4)
regime_and_fault                              FD002->FD003, FD004->FD001          1.234× ± 0.208 (2/4)  0.989× ± 0.015 (2/4)  1.000× ± 0.000 (2/4)  1.188× ± 0.115 (2/4)  1.000× ± 0.000 (2/4)
regime_only                                   FD002->FD001, FD004->FD003          1.061× ± 0.018 (2/4)  0.995× ± 0.003 (2/4)  1.000× ± 0.000 (2/4)  1.078× ± 0.059 (2/4)  1.000× ± 0.000 (2/4)
```

### Variant B (`target_train_normalized` — Target-Statistics Renormalization Sensitivity Analysis) Shift-Type Summary
- **Note on Zero-Train Models:** Zero-train models (`persistence`, `linear_trend`, `hankel_dmd_local`) are removed from this table because under `target_train_normalized` their `B` test predictions and targets equal `B->B` by construction (`1.000×` gap ratio identically).
```text
model            hankel_dmd_global_per_dataset                  lstm
shift_type                                                          
fault_only                1.816× ± 0.812 (4/4)  1.735× ± 0.627 (4/4)
regime_and_fault          1.540× ± 0.292 (4/4)  1.457× ± 0.098 (4/4)
regime_only               1.247× ± 0.192 (4/4)  1.164× ± 0.101 (4/4)
```

### Transfer Asymmetry (`source_scaled` Valid Cells)
- **Richer -> Simpler vs Simpler -> Richer:** Transferring from richer conditions (2 fault modes or 6 operating regimes: `FD003->FD001`, `FD004->FD002`, `FD002->FD001`, `FD004->FD003`, `FD002->FD003`, `FD004->FD001`) incurs only `1.02–1.27×` gap for LSTM (`1.01–1.38×` for Global DMD), whereas the reverse simpler -> richer valid `fault_only` transfer (`FD001 -> FD003`) is substantially larger (`1.41×` LSTM, `1.63×` Global DMD; reverse `FD003 -> FD001` is `1.02×` LSTM, `1.01×` Global DMD).

### Cell Validity & Out-of-Range Audit (`h=20`)
```text
                variant source_dataset target_dataset       shift_type          validity_status  out_of_range_pct_mean
          source_scaled          FD001          FD001      same_domain                    valid                   0.01
          source_scaled          FD001          FD002      regime_only invalid: scaler mismatch                  78.12
          source_scaled          FD001          FD003       fault_only                    valid                   2.48
          source_scaled          FD001          FD004 regime_and_fault invalid: scaler mismatch                  78.48
          source_scaled          FD002          FD001      regime_only                    valid                   0.03
          source_scaled          FD002          FD002      same_domain                    valid                   0.02
          source_scaled          FD002          FD003 regime_and_fault                    valid                   3.62
          source_scaled          FD002          FD004       fault_only                    valid                   2.48
          source_scaled          FD003          FD001       fault_only                    valid                   0.01
          source_scaled          FD003          FD002 regime_and_fault invalid: scaler mismatch                  77.47
          source_scaled          FD003          FD003      same_domain                    valid                   0.02
          source_scaled          FD003          FD004      regime_only invalid: scaler mismatch                  77.46
          source_scaled          FD004          FD001 regime_and_fault                    valid                   0.03
          source_scaled          FD004          FD002       fault_only                    valid                   0.02
          source_scaled          FD004          FD003      regime_only                    valid                   0.02
          source_scaled          FD004          FD004      same_domain                    valid                   0.02
target_train_normalized          FD001          FD001      same_domain                    valid                   0.01
target_train_normalized          FD001          FD002      regime_only                    valid                   0.02
target_train_normalized          FD001          FD003       fault_only                    valid                   0.02
target_train_normalized          FD001          FD004 regime_and_fault                    valid                   0.02
target_train_normalized          FD002          FD001      regime_only                    valid                   0.01
target_train_normalized          FD002          FD002      same_domain                    valid                   0.02
target_train_normalized          FD002          FD003 regime_and_fault                    valid                   0.02
target_train_normalized          FD002          FD004       fault_only                    valid                   0.02
target_train_normalized          FD003          FD001       fault_only                    valid                   0.01
target_train_normalized          FD003          FD002 regime_and_fault                    valid                   0.02
target_train_normalized          FD003          FD003      same_domain                    valid                   0.02
target_train_normalized          FD003          FD004      regime_only                    valid                   0.02
target_train_normalized          FD004          FD001 regime_and_fault                    valid                   0.01
target_train_normalized          FD004          FD002       fault_only                    valid                   0.02
target_train_normalized          FD004          FD003      regime_only                    valid                   0.02
target_train_normalized          FD004          FD004      same_domain                    valid                   0.02
```

### Diagnostic Only (Not Part of Frozen Results) — Uncapped vs Eigenvalue-Capped Global DMD on Invalid Cells (`h=20`, `rmse_common`)
- **Diagnostic Conclusion:** Capping unstable DMD eigenvalues (`|lambda| <= 1.0`) reduced the extreme `rmse_common` error on `FD001 -> FD002/FD004` invalid cells by only `~18.8%` (`~23.6%` mean across the 4 invalid cells), confirming that scaler mismatch (`77.5%–78.5%` out-of-range inputs), rather than spectral instability, dominates the raw invalid-cell error.
```text
source_dataset target_dataset  uncapped_max_eig_abs_mean  capped_eig_cap  n_stabilized_eigenvalues_mean  uncapped_value_mean  capped_value_mean  reduction_pct  out_of_range_pct_mean
         FD001          FD002                     1.0193             1.0                            2.0              26.7328            21.7079        18.7968                78.1189
         FD001          FD004                     1.0193             1.0                            2.0              26.4628            21.4869        18.8033                78.4755
         FD003          FD002                     1.0182             1.0                            3.0               5.1055             3.6523        28.4631                77.4734
         FD003          FD004                     1.0182             1.0                            3.0               5.0457             3.6142        28.3720                77.4642
```

## Experiment 7 — Truncated-Engine Ablation (Single Shared TRAIN-Full Scaler + Paired 95% Bootstrap CIs)

- **Single-Scaler Alignment:** BOTH `with_truncated` and `without_truncated` use ONE KMeans model and ONE min-max scaler fitted strictly on the TRAIN full-run engines only (`~496` engines), ensuring truncated trajectories cannot shift feature normalization.

### 100%-Split Comparison Across All 5 Models (`h=20`)
```text
train_mode                                      with_truncated without_truncated
metric          model                                                           
rmse            hankel_dmd_global_per_dataset  0.0815 ± 0.0007   0.0814 ± 0.0007
                hankel_dmd_local               0.0901 ± 0.0006   0.0901 ± 0.0006
                linear_trend                   0.0952 ± 0.0005   0.0952 ± 0.0005
                lstm                           0.0777 ± 0.0004   0.0787 ± 0.0013
                persistence                    0.1141 ± 0.0008   0.1141 ± 0.0008
rmse_common     hankel_dmd_global_per_dataset  0.0252 ± 0.0003   0.0252 ± 0.0002
                hankel_dmd_local               0.0284 ± 0.0004   0.0284 ± 0.0004
                linear_trend                   0.0272 ± 0.0002   0.0272 ± 0.0002
                lstm                           0.0224 ± 0.0001   0.0230 ± 0.0008
                persistence                    0.0345 ± 0.0004   0.0345 ± 0.0004
rmse_common_cum hankel_dmd_global_per_dataset  0.0226 ± 0.0001   0.0226 ± 0.0001
                hankel_dmd_local               0.0244 ± 0.0002   0.0244 ± 0.0002
                linear_trend                   0.0239 ± 0.0001   0.0239 ± 0.0001
                lstm                           0.0212 ± 0.0001   0.0215 ± 0.0004
                persistence                    0.0307 ± 0.0002   0.0307 ± 0.0002
rmse_orig_scale hankel_dmd_global_per_dataset  2.0295 ± 0.0331   2.0367 ± 0.0308
                hankel_dmd_local               2.2578 ± 0.0585   2.2578 ± 0.0585
                linear_trend                   2.1008 ± 0.0307   2.1008 ± 0.0307
                lstm                           1.7396 ± 0.0236   1.7877 ± 0.0776
                persistence                    2.7253 ± 0.0562   2.7253 ± 0.0562
```

### Paired Per-Engine Differences (`with - without`) Across Nested Fractions with 95% Bootstrap CI (`B=2000`)
```text
         metric  pct                         model  n_train_with_mean  n_train_without_mean  n_seeds_with_better  n_seeds  n_unique_test_engines                       diff_ci  ci_excludes_zero  pct_change
    rmse_common    5 hankel_dmd_global_per_dataset               52.0                  26.0                    5        5                    392 -0.00168 [-0.00216, -0.00122]              True     -5.9735
rmse_common_cum    5 hankel_dmd_global_per_dataset               52.0                  26.0                    5        5                    392 -0.00135 [-0.00178, -0.00095]              True     -5.4616
    rmse_common    5                          lstm               52.0                  26.0                    5        5                    392 -0.00282 [-0.00318, -0.00247]              True     -9.5364
rmse_common_cum    5                          lstm               52.0                  26.0                    5        5                    392 -0.00250 [-0.00281, -0.00219]              True     -9.3895
    rmse_common   10 hankel_dmd_global_per_dataset               98.0                  49.0                    5        5                    392 -0.00055 [-0.00077, -0.00033]              True     -2.0791
rmse_common_cum   10 hankel_dmd_global_per_dataset               98.0                  49.0                    5        5                    392 -0.00049 [-0.00071, -0.00030]              True     -2.1057
    rmse_common   10                          lstm               98.0                  49.0                    5        5                    392 -0.00041 [-0.00054, -0.00028]              True     -1.6199
rmse_common_cum   10                          lstm               98.0                  49.0                    4        5                    392 -0.00035 [-0.00043, -0.00027]              True     -1.5330
    rmse_common   25 hankel_dmd_global_per_dataset              251.0                 126.0                    5        5                    392 -0.00012 [-0.00023, -0.00003]              True     -0.4790
rmse_common_cum   25 hankel_dmd_global_per_dataset              251.0                 126.0                    5        5                    392 -0.00008 [-0.00013, -0.00004]              True     -0.3684
    rmse_common   25                          lstm              251.0                 126.0                    4        5                    392 -0.00016 [-0.00027, -0.00006]              True     -0.6497
rmse_common_cum   25                          lstm              251.0                 126.0                    4        5                    392 -0.00012 [-0.00018, -0.00007]              True     -0.5545
    rmse_common   50 hankel_dmd_global_per_dataset              496.0                 248.0                    5        5                    392 -0.00005 [-0.00012, +0.00001]             False     -0.2123
rmse_common_cum   50 hankel_dmd_global_per_dataset              496.0                 248.0                    5        5                    392 -0.00004 [-0.00007, -0.00001]              True     -0.1946
    rmse_common   50                          lstm              496.0                 248.0                    3        5                    392 -0.00012 [-0.00020, -0.00003]              True     -0.4984
rmse_common_cum   50                          lstm              496.0                 248.0                    3        5                    392 -0.00004 [-0.00009, +0.00000]             False     -0.1921
    rmse_common   75 hankel_dmd_global_per_dataset              747.0                 374.0                    3        5                    392 -0.00002 [-0.00008, +0.00004]             False     -0.0628
rmse_common_cum   75 hankel_dmd_global_per_dataset              747.0                 374.0                    5        5                    392 -0.00002 [-0.00005, +0.00001]             False     -0.0930
    rmse_common   75                          lstm              747.0                 374.0                    3        5                    392 -0.00006 [-0.00013, +0.00000]             False     -0.2774
rmse_common_cum   75                          lstm              747.0                 374.0                    3        5                    392 -0.00005 [-0.00009, -0.00001]              True     -0.2284
    rmse_common  100 hankel_dmd_global_per_dataset              991.0                 496.0                    4        5                    392 -0.00002 [-0.00008, +0.00004]             False     -0.0754
rmse_common_cum  100 hankel_dmd_global_per_dataset              991.0                 496.0                    5        5                    392 -0.00002 [-0.00005, +0.00001]             False     -0.0910
    rmse_common  100              hankel_dmd_local              991.0                 496.0                    0        5                    392 +0.00000 [+0.00000, +0.00000]             False      0.0000
rmse_common_cum  100              hankel_dmd_local              991.0                 496.0                    0        5                    392 +0.00000 [+0.00000, +0.00000]             False      0.0000
    rmse_common  100                  linear_trend              991.0                 496.0                    0        5                    392 +0.00000 [+0.00000, +0.00000]             False      0.0000
rmse_common_cum  100                  linear_trend              991.0                 496.0                    0        5                    392 +0.00000 [+0.00000, +0.00000]             False      0.0000
    rmse_common  100                          lstm              991.0                 496.0                    5        5                    392 -0.00053 [-0.00067, -0.00040]              True     -2.3004
rmse_common_cum  100                          lstm              991.0                 496.0                    5        5                    392 -0.00028 [-0.00034, -0.00022]              True     -1.2851
    rmse_common  100                   persistence              991.0                 496.0                    0        5                    392 +0.00000 [+0.00000, +0.00000]             False      0.0000
rmse_common_cum  100                   persistence              991.0                 496.0                    0        5                    392 +0.00000 [+0.00000, +0.00000]             False      0.0000
```

### Matched Total-Engine Budget (`with_truncated 50%` ≈ 496 mixed vs `without_truncated 100%` ≈ 496 full-only)
```text
         metric                         model  n_train_with50_mean  n_train_without100_mean  value_with_mean  value_without_mean  n_seeds_with_better                       diff_ci  ci_excludes_zero
    rmse_common hankel_dmd_global_per_dataset                496.0                    496.0           0.0252              0.0252                    0 +0.00006 [-0.00001, +0.00013]             False
rmse_common_cum hankel_dmd_global_per_dataset                496.0                    496.0           0.0226              0.0226                    1 +0.00002 [-0.00001, +0.00005]             False
rmse_orig_scale hankel_dmd_global_per_dataset                496.0                    496.0           2.0369              2.0338                    2 +0.00306 [-0.00515, +0.01126]             False
    rmse_common                          lstm                496.0                    496.0           0.0233              0.0230                    1 +0.00032 [+0.00022, +0.00043]              True
rmse_common_cum                          lstm                496.0                    496.0           0.0217              0.0215                    1 +0.00013 [+0.00008, +0.00019]              True
rmse_orig_scale                          lstm                496.0                    496.0           1.8223              1.7894                    1 +0.03293 [+0.02073, +0.04537]              True
```

## Experiment 8 — Conditional N-CMAPSS (Skipped)

- **Status:** `skipped` (`data\processed\ncmapss_cycle_level.parquet` absent).
- **Reason:** Stage 1B did not produce data/processed/ncmapss_cycle_level.parquet because official NASA N-CMAPSS archive links returned HTTP 403/404 and external third-party mirrors lacked verifiable pre-download archive sizes/checksums under Stage 1B safety rules (see data/raw/SOURCE.md).

## Validity and Limitations

1. **Invalid Transfer Cells (`source_scaled`) & Sensitivity Renormalization:** 4 cross-dataset pairs (`FD001/FD003 -> FD002/FD004`) exceed the 10% out-of-range limit (~77–78% outside source sea-level bounds) because single-condition source scalers never observe multi-altitude regimes; they are separated into `exp6_invalid_cells_raw.csv` and excluded from aggregate shift metrics. Variant B (`target_train_normalized`) acts only as a target-statistics renormalization sensitivity analysis keeping inputs bounded (`<= 0.02%` OOR), which worsens valid cross-subset cells relative to Variant A (e.g., `FD003->FD001` `1.55×` vs `1.02×` for LSTM) because target inputs are rescaled relative to the source model's learned physical calibration.
2. **Scaling Confounds & Shift Coverage Asymmetry:** Per-dataset min-max normalization expands denominators on 2-fault subsets (`FD003`, `FD004`) relative to 1-fault subsets (`FD001`, `FD002`) and inflates denominators across 6 regimes under global scaling; cross-dataset comparisons therefore use `rmse_common`, and `source_scaled` `regime_only` / `regime_and_fault` valid cells cover only `multi-regime -> single-regime` transfers.
3. **Experiment 8 Skipped:** Stage 1B did not produce data/processed/ncmapss_cycle_level.parquet because official NASA N-CMAPSS archive links returned HTTP 403/404 and external third-party mirrors lacked verifiable pre-download archive sizes/checksums under Stage 1B safety rules (see data/raw/SOURCE.md).
4. **5-Seed Overlapping-Engine Variability & Non-Significant Deltas:** Unified seeds `0–4` split overlapping partitions of the same 1,416 C-MAPSS engines; Exp 7 paired bootstrap CIs explicitly resample over unique held-out test engines, and no difference is claimed as an improvement where the 95% bootstrap CI includes zero (`ci_excludes_zero == False`).
5. **Frozen Hyperparameters:** All models retain their `pre-test-freeze` unified hyperparameters across smaller nested subsets, single-dataset splits, and cross-dataset transfers without per-condition re-tuning.

## Runtimes

- Runtimes recorded in execution logs.

## Figures

- `exp5_subsets_and_regimes.png`
- `exp6_transfer_heatmaps.png`
- `exp6_transfer_target_norm.png`
- `exp7_truncated_ablation.png`

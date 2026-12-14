# Stage 7D Diagnostics: Experiments 1–4 (Noise Floor, Excess Error, 15-Seed Retuning, & Bootstrap CIs)

- **Git Commit:** `363bc4530bee3e8d05994b735f8a8d5e43c9f190`
- **Config SHA-256:** `fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b`
- **Primary Cross-Dataset Metric (Headline Everywhere):** `rmse_common` (physical RMSE divided by pooled unified TRAIN sensor std, engine-equal weighted) alongside `skill_vs_persistence = 1 - RMSE / RMSE_persistence` and paired 95% bootstrap intervals over unique held-out test engines (`B=2000`).
- **Excess Error Over Noise Floor:** Reported strictly in **Appendix A** tables (`excess_error = sqrt(max(RMSE^2 - floor^2, 0))`, always accompanied by its `[floor * 1.10, floor * 0.90]` sensitivity range).

## Experiment 1 — Forecast Horizon Headline Table (`h = 1` & `h = 20`, `rmse_common` & Skill)

```text
dataset                         model   rmse_h1_fmt  rmse_h20_fmt  skill_h1  skill_h20 first_loss_horizon_note
unified                   persistence 0.0285±0.0002 0.0325±0.0003    0.0000     0.0000               reference
unified                  linear_trend 0.0215±0.0001 0.0264±0.0002    0.2472     0.1874             never (>20)
unified              hankel_dmd_local 0.0217±0.0001 0.0262±0.0003    0.2392     0.1946             never (>20)
unified hankel_dmd_global_per_dataset 0.0207±0.0001 0.0240±0.0001    0.2732     0.2615             never (>20)
unified                          lstm 0.0205±0.0001 0.0219±0.0002    0.2822     0.3260             never (>20)
  FD001                   persistence 0.0265±0.0002 0.0314±0.0005    0.0000     0.0000               reference
  FD001                  linear_trend 0.0201±0.0001 0.0250±0.0002    0.2434     0.2014             never (>20)
  FD001              hankel_dmd_local 0.0202±0.0001 0.0259±0.0006    0.2376     0.1748             never (>20)
  FD001 hankel_dmd_global_per_dataset 0.0193±0.0001 0.0231±0.0003    0.2734     0.2633             never (>20)
  FD001                          lstm 0.0192±0.0001 0.0208±0.0002    0.2749     0.3364             never (>20)
  FD002                   persistence 0.0292±0.0004 0.0326±0.0005    0.0000     0.0000               reference
  FD002                  linear_trend 0.0219±0.0002 0.0266±0.0003    0.2509     0.1824             never (>20)
  FD002              hankel_dmd_local 0.0222±0.0002 0.0260±0.0004    0.2413     0.2028             never (>20)
  FD002 hankel_dmd_global_per_dataset 0.0211±0.0002 0.0242±0.0002    0.2763     0.2573             never (>20)
  FD002                          lstm 0.0209±0.0003 0.0223±0.0002    0.2858     0.3153             never (>20)
  FD003                   persistence 0.0267±0.0003 0.0314±0.0007    0.0000     0.0000               reference
  FD003                  linear_trend 0.0202±0.0002 0.0251±0.0004    0.2408     0.2002             never (>20)
  FD003              hankel_dmd_local 0.0204±0.0002 0.0254±0.0008    0.2361     0.1911             never (>20)
  FD003 hankel_dmd_global_per_dataset 0.0196±0.0002 0.0232±0.0005    0.2664     0.2595             never (>20)
  FD003                          lstm 0.0194±0.0002 0.0206±0.0002    0.2716     0.3437             never (>20)
  FD004                   persistence 0.0295±0.0003 0.0334±0.0002    0.0000     0.0000               reference
  FD004                  linear_trend 0.0222±0.0001 0.0273±0.0003    0.2471     0.1817             never (>20)
  FD004              hankel_dmd_local 0.0224±0.0001 0.0268±0.0003    0.2386     0.1955             never (>20)
  FD004 hankel_dmd_global_per_dataset 0.0214±0.0001 0.0245±0.0003    0.2725     0.2657             never (>20)
  FD004                          lstm 0.0211±0.0001 0.0225±0.0002    0.2851     0.3257             never (>20)
```

### Paired 95% Bootstrap CI (`LSTM - Global DMD`, `B=2000`, `rmse_common`)
```text
dataset  horizon  n_unique_engines                                                    diff_ci
unified        1               740  -0.00026 [-0.00028, -0.00023] (CI != 0; wins L/D=618/122)
unified        5               740   -0.00053 [-0.00058, -0.00049] (CI != 0; wins L/D=672/68)
unified       10               740   -0.00095 [-0.00103, -0.00088] (CI != 0; wins L/D=682/58)
unified       20               740   -0.00211 [-0.00225, -0.00197] (CI != 0; wins L/D=687/53)
  FD001        1               101 -0.00004 [-0.00011, +0.00003] (CI spans 0; wins L/D=60/41)
  FD001        5               101    -0.00039 [-0.00050, -0.00029] (CI != 0; wins L/D=78/23)
  FD001       10               101    -0.00092 [-0.00111, -0.00073] (CI != 0; wins L/D=83/18)
  FD001       20               101    -0.00233 [-0.00278, -0.00192] (CI != 0; wins L/D=84/17)
  FD002        1               270   -0.00028 [-0.00032, -0.00025] (CI != 0; wins L/D=241/29)
  FD002        5               270   -0.00049 [-0.00055, -0.00044] (CI != 0; wins L/D=244/26)
  FD002       10               270   -0.00086 [-0.00096, -0.00077] (CI != 0; wins L/D=248/22)
  FD002       20               270   -0.00186 [-0.00205, -0.00167] (CI != 0; wins L/D=255/15)
  FD003        1               111    -0.00013 [-0.00019, -0.00007] (CI != 0; wins L/D=74/37)
  FD003        5               111    -0.00053 [-0.00064, -0.00042] (CI != 0; wins L/D=97/14)
  FD003       10               111   -0.00111 [-0.00134, -0.00089] (CI != 0; wins L/D=101/10)
  FD003       20               111   -0.00261 [-0.00313, -0.00212] (CI != 0; wins L/D=100/11)
  FD004        1               258   -0.00037 [-0.00042, -0.00032] (CI != 0; wins L/D=243/15)
  FD004        5               258    -0.00062 [-0.00072, -0.00054] (CI != 0; wins L/D=253/5)
  FD004       10               258    -0.00098 [-0.00116, -0.00084] (CI != 0; wins L/D=250/8)
  FD004       20               258   -0.00205 [-0.00231, -0.00182] (CI != 0; wins L/D=248/10)
```

## Experiment 2 — Training-Set Size (`5–100%`, 15 Seeds for `5–25%`, Frozen Primary + Val-Retuned)

### Test `rmse_common` & `skill_vs_persistence` at `h=20` Across Nested Fractions
```text
model                                  hankel_dmd_global                       lstm
series  pct n_eng_int n_seeds                                                      
frozen  5   52        15       0.0248±0.0009 (sk=+0.234)  0.0249±0.0014 (sk=+0.231)
        10  98        15       0.0243±0.0004 (sk=+0.249)  0.0234±0.0003 (sk=+0.277)
        25  251       15       0.0241±0.0002 (sk=+0.257)  0.0229±0.0002 (sk=+0.294)
        50  496       5        0.0240±0.0002 (sk=+0.260)  0.0225±0.0002 (sk=+0.307)
        75  747       5        0.0240±0.0002 (sk=+0.261)  0.0222±0.0004 (sk=+0.316)
        100 991       5        0.0240±0.0001 (sk=+0.261)  0.0219±0.0002 (sk=+0.326)
retuned 5   52        15       0.0245±0.0003 (sk=+0.245)  0.0241±0.0004 (sk=+0.255)
        10  98        15       0.0243±0.0003 (sk=+0.251)  0.0234±0.0002 (sk=+0.279)
        25  251       15       0.0241±0.0002 (sk=+0.257)  0.0229±0.0002 (sk=+0.294)
        50  496       5        0.0241±0.0001 (sk=+0.260)  0.0224±0.0005 (sk=+0.311)
        75  747       5        0.0240±0.0002 (sk=+0.261)  0.0220±0.0002 (sk=+0.323)
        100 991       5        0.0240±0.0002 (sk=+0.261)  0.0218±0.0001 (sk=+0.328)
```

### Zero-Training-Engine Reference Models (`rmse_common` & `rmse`, `h=20`)
```text
           model      metric  horizon  n_seeds  rmse_mean  rmse_std                               git_commit                                                      config_hash
hankel_dmd_local        rmse       20       15    0.08509   0.00082 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
    linear_trend        rmse       20       15    0.09293   0.00094 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
     persistence        rmse       20       15    0.10938   0.00092 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
hankel_dmd_local rmse_common       20       15    0.02614   0.00031 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
    linear_trend rmse_common       20       15    0.02642   0.00025 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
     persistence rmse_common       20       15    0.03239   0.00029 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
```

### Paired 95% Bootstrap CI (`LSTM - Global DMD`, `B=2000`, `rmse_common`, `h=20`)
```text
 series  pct  n_eng_int  n_seeds  n_unique_test_engines                                                      diff_ci
 frozen    5         52       15                   1228 +0.00008 [-0.00012, +0.00028] (CI spans 0; wins L/D=627/601)
 frozen   10         98       15                   1228    -0.00091 [-0.00103, -0.00080] (CI != 0; wins L/D=923/305)
 frozen   25        251       15                   1228   -0.00122 [-0.00130, -0.00113] (CI != 0; wins L/D=1040/188)
 frozen   50        496        5                    740     -0.00155 [-0.00166, -0.00143] (CI != 0; wins L/D=671/69)
 frozen   75        747        5                    740     -0.00180 [-0.00194, -0.00167] (CI != 0; wins L/D=675/65)
 frozen  100        991        5                    740     -0.00211 [-0.00226, -0.00197] (CI != 0; wins L/D=687/53)
retuned    5         52       15                   1228    -0.00033 [-0.00042, -0.00023] (CI != 0; wins L/D=756/472)
retuned   10         98       15                   1228    -0.00091 [-0.00099, -0.00082] (CI != 0; wins L/D=961/267)
retuned   25        251       15                   1228   -0.00121 [-0.00129, -0.00113] (CI != 0; wins L/D=1055/173)
retuned   50        496        5                    740     -0.00166 [-0.00180, -0.00154] (CI != 0; wins L/D=662/78)
retuned   75        747        5                    740     -0.00204 [-0.00219, -0.00190] (CI != 0; wins L/D=690/50)
retuned  100        991        5                    740     -0.00218 [-0.00234, -0.00203] (CI != 0; wins L/D=675/65)
```

### First Fraction Where 95% Bootstrap CI Excludes Zero (Frozen vs Retuned)
```text
 series          metric  horizon  first_pct_ci_excludes_zero  first_n_train_engines direction_at_first  first_pct_lstm_better_ci                                               first_fraction_note                               git_commit                                                      config_hash
 frozen            rmse        1                           5                   52.0  Global DMD < LSTM                        25  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
 frozen            rmse       20                          10                   98.0  LSTM < Global DMD                        10 first fraction CI excludes zero: 10% (~98 eng, LSTM < Global DMD) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
 frozen     rmse_common        1                           5                   52.0  Global DMD < LSTM                        25  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
 frozen     rmse_common       20                          10                   98.0  LSTM < Global DMD                        10 first fraction CI excludes zero: 10% (~98 eng, LSTM < Global DMD) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
 frozen rmse_common_cum        1                           5                   52.0  Global DMD < LSTM                        25  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
 frozen rmse_common_cum       20                           5                   52.0  Global DMD < LSTM                        10  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
retuned            rmse        1                           5                   52.0  Global DMD < LSTM                        25  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
retuned            rmse       20                           5                   52.0  LSTM < Global DMD                         5  first fraction CI excludes zero: 5% (~52 eng, LSTM < Global DMD) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
retuned     rmse_common        1                           5                   52.0  Global DMD < LSTM                        25  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
retuned     rmse_common       20                           5                   52.0  LSTM < Global DMD                         5  first fraction CI excludes zero: 5% (~52 eng, LSTM < Global DMD) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
retuned rmse_common_cum        1                           5                   52.0  Global DMD < LSTM                        25  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
retuned rmse_common_cum       20                           5                   52.0  Global DMD < LSTM                        10  first fraction CI excludes zero: 5% (~52 eng, Global DMD < LSTM) 88e6f72aa31b2936975b4e6678de6645c210a634 fc87cd247d3aa10cf20809f83fcfa94c865d9c00537377c988b85fc8480d964b
```

### Unified Total Compute Cost Summary (`Tuning + Fit + Predict / 1k Windows` + Device)
- Device note: LSTM tuning/fit/batched inference ran on CUDA (`RTX 5050 Laptop GPU`); DMD & baselines executed on CPU NumPy. Speed-ups are omitted without tuning cost and device context beside them.
```text
                        model                     device  n_params                                                   tuning_cost  fit_time_1seed_sec  predict_ms_per_1k     total_cost_summary
hankel_dmd_global_per_dataset                CPU (NumPy)         0 N/A in Stage 4 CSV (600 val configs; Exp2 retune=75.83s/seed)              0.6778              34.68 fit=0.678s (+val grid)
             hankel_dmd_local                CPU (NumPy)         0                          N/A in Stage 4 CSV (240 val configs)              0.0000             119.53 fit=0.000s (+val grid)
                 linear_trend                CPU (NumPy)         0                                 k grid (30 val sweeps, 0 fit)              0.0000               3.82             fit=0.000s
                         lstm CUDA (RTX 5050 Laptop GPU)    103664                                       2237.65s (36 grid runs)             78.6107              14.47  2316.26s (grid+1 fit)
                  persistence                CPU (NumPy)         0                                                  0.00s (none)              0.0000               0.48                 0.000s
```

### Exp 2 Separate Tuning Cost vs Final Fit Cost (`sec`, Mean Across Seeds)
- Note: `frozen` `50–100%` LSTM shows `fit_time_mean_sec = 0.000` where pre-existing frozen checkpoints (`seeds 0–4`) were loaded rather than re-fitted; fresh single-fit wall times appear in `frozen 5–25%` (`10/15` fresh extra seeds) and across all `retuned` rows.
```text
 series  pct  n_eng_int  n_seeds             model  tuning_time_mean_sec  fit_time_mean_sec
 frozen    5         52       15 hankel_dmd_global                 0.000              0.930
 frozen   10         98       15 hankel_dmd_global                 0.000              0.855
 frozen   25        251       15 hankel_dmd_global                 0.000              1.105
 frozen   50        496        5 hankel_dmd_global                 0.000              5.390
 frozen   75        747        5 hankel_dmd_global                 0.000              9.199
 frozen  100        991        5 hankel_dmd_global                 0.000             11.676
 frozen    5         52       15              lstm                 0.000              6.747
 frozen   10         98       15              lstm                 0.000              8.069
 frozen   25        251       15              lstm                 0.000             12.773
 frozen   50        496        5              lstm                 0.000              0.000
 frozen   75        747        5              lstm                 0.000              0.000
 frozen  100        991        5              lstm                 0.000              0.000
retuned    5         52       15 hankel_dmd_global                20.068              0.475
retuned   10         98       15 hankel_dmd_global                19.932              0.363
retuned   25        251       15 hankel_dmd_global                22.093              0.643
retuned   50        496        5 hankel_dmd_global                45.729              5.195
retuned   75        747        5 hankel_dmd_global                63.986              8.235
retuned  100        991        5 hankel_dmd_global                75.829             10.557
retuned    5         52       15              lstm               105.791             10.353
retuned   10         98       15              lstm               139.978             12.527
retuned   25        251       15              lstm               264.099             19.453
retuned   50        496        5              lstm               435.942             29.615
retuned   75        747        5              lstm               728.521             48.884
retuned  100        991        5              lstm               876.725             65.253
```

- **Supported Claim Summary (`rmse_common`, `h=20`):** Frozen series: `first fraction CI excludes zero: 10% (~98 eng, LSTM < Global DMD)`. Val-retuned series: `first fraction CI excludes zero: 5% (~52 eng, LSTM < Global DMD)`. Any comparison whose 95% CI spans zero is treated as inconclusive rather than a win.

## Experiment 3 — Input Sensor Noise Sensitivity ("Train Clean, Test Noisy" vs Noise-Trained `0.05` & `0.10`)

### Clean-Trained (`"train clean, test noisy"`) Across Test Noise `σ` (`h=20`, `rmse_common`)
```text
sigma                                                      0.00                              0.01                              0.02                              0.05                              0.10                              0.20
model                                                                                                                                                                                                                                    
hankel_dmd_global_per_dataset  0.0240±0.0001 (1.00×, sk=+0.261)  0.0240±0.0001 (1.00×, sk=+0.270)  0.0241±0.0001 (1.01×, sk=+0.293)  0.0248±0.0001 (1.04×, sk=+0.392)  0.0270±0.0002 (1.12×, sk=+0.528)  0.0334±0.0004 (1.39×, sk=+0.654)
hankel_dmd_local               0.0262±0.0003 (1.00×, sk=+0.195)  0.0262±0.0003 (1.00×, sk=+0.204)  0.0264±0.0003 (1.01×, sk=+0.228)  0.0273±0.0003 (1.04×, sk=+0.332)  0.0301±0.0003 (1.15×, sk=+0.473)  0.0389±0.0002 (1.49×, sk=+0.597)
linear_trend                   0.0264±0.0002 (1.00×, sk=+0.187)  0.0267±0.0002 (1.01×, sk=+0.189)  0.0276±0.0002 (1.04×, sk=+0.192)  0.0324±0.0001 (1.23×, sk=+0.206)  0.0443±0.0002 (1.68×, sk=+0.224)  0.0736±0.0006 (2.79×, sk=+0.238)
lstm                           0.0219±0.0002 (1.00×, sk=+0.326)  0.0220±0.0002 (1.00×, sk=+0.332)  0.0222±0.0002 (1.01×, sk=+0.349)  0.0237±0.0002 (1.08×, sk=+0.421)  0.0276±0.0003 (1.26×, sk=+0.516)  0.0387±0.0016 (1.77×, sk=+0.600)
persistence                    0.0325±0.0003 (1.00×, sk=+0.000)  0.0329±0.0003 (1.01×, sk=+0.000)  0.0341±0.0002 (1.05×, sk=+0.000)  0.0408±0.0002 (1.26×, sk=+0.000)  0.0571±0.0003 (1.76×, sk=+0.000)  0.0967±0.0008 (2.98×, sk=+0.000)
```

### Clean-Trained vs Noise-Trained (`train_noise = 0.05` & `0.10`) Across Test Noise `σ` (`h=20`, `rmse_common`)
- Caption: Targets remain clean (`floor` unchanged); input noise of standard deviation `train_noise` is injected during training for noisy regimes.
```text
sigma                                                                                           0.00                              0.01                              0.02                              0.05                              0.10                              0.20
train_protocol                       model                                                                                                                                                                                                                                    
train clean, test noisy              hankel_dmd_global_per_dataset  0.0240±0.0001 (1.00×, sk=+0.261)  0.0240±0.0001 (1.00×, sk=+0.270)  0.0241±0.0001 (1.01×, sk=+0.293)  0.0248±0.0001 (1.04×, sk=+0.392)  0.0270±0.0002 (1.12×, sk=+0.528)  0.0334±0.0004 (1.39×, sk=+0.654)
                                     lstm                           0.0219±0.0002 (1.00×, sk=+0.326)  0.0220±0.0002 (1.00×, sk=+0.332)  0.0222±0.0002 (1.01×, sk=+0.349)  0.0237±0.0002 (1.08×, sk=+0.421)  0.0276±0.0003 (1.26×, sk=+0.516)  0.0387±0.0016 (1.77×, sk=+0.600)
train noisy (sigma=0.05), test noisy hankel_dmd_global_per_dataset  0.0238±0.0002 (1.00×, sk=+0.267)  0.0238±0.0002 (1.00×, sk=+0.276)  0.0239±0.0002 (1.01×, sk=+0.299)  0.0246±0.0002 (1.03×, sk=+0.398)  0.0266±0.0002 (1.12×, sk=+0.535)  0.0327±0.0003 (1.37×, sk=+0.662)
                                     lstm                           0.0224±0.0001 (1.00×, sk=+0.312)  0.0224±0.0001 (1.00×, sk=+0.320)  0.0225±0.0001 (1.00×, sk=+0.342)  0.0229±0.0001 (1.03×, sk=+0.438)  0.0245±0.0001 (1.09×, sk=+0.572)  0.0295±0.0004 (1.32×, sk=+0.695)
train noisy (sigma=0.10), test noisy hankel_dmd_global_per_dataset  0.0240±0.0002 (1.00×, sk=+0.260)  0.0241±0.0002 (1.00×, sk=+0.269)  0.0241±0.0002 (1.00×, sk=+0.293)  0.0246±0.0002 (1.02×, sk=+0.397)  0.0262±0.0002 (1.09×, sk=+0.541)  0.0312±0.0001 (1.30×, sk=+0.677)
                                     lstm                           0.0231±0.0001 (1.00×, sk=+0.288)  0.0232±0.0001 (1.00×, sk=+0.297)  0.0232±0.0001 (1.00×, sk=+0.320)  0.0235±0.0001 (1.01×, sk=+0.426)  0.0243±0.0001 (1.05×, sk=+0.574)  0.0273±0.0002 (1.18×, sk=+0.718)
```

### Paired 95% Bootstrap CI (`LSTM - Global DMD`, `h=20`, `rmse_common`)
```text
 train_noise_sigma  sigma  n_unique_engines                                                   diff_ci
              0.00   0.00               740  -0.00211 [-0.00225, -0.00197] (CI != 0; wins L/D=687/53)
              0.00   0.01               740  -0.00206 [-0.00221, -0.00192] (CI != 0; wins L/D=681/59)
              0.00   0.02               740  -0.00193 [-0.00207, -0.00178] (CI != 0; wins L/D=672/68)
              0.00   0.05               740 -0.00120 [-0.00134, -0.00106] (CI != 0; wins L/D=537/203)
              0.00   0.10               740 +0.00064 [+0.00048, +0.00080] (CI != 0; wins L/D=233/507)
              0.00   0.20               740  +0.00530 [+0.00499, +0.00560] (CI != 0; wins L/D=57/683)
              0.05   0.00               740  -0.00145 [-0.00155, -0.00134] (CI != 0; wins L/D=668/72)
              0.05   0.01               740  -0.00145 [-0.00156, -0.00134] (CI != 0; wins L/D=662/78)
              0.05   0.02               740  -0.00148 [-0.00158, -0.00138] (CI != 0; wins L/D=675/65)
              0.05   0.05               740  -0.00164 [-0.00174, -0.00155] (CI != 0; wins L/D=697/43)
              0.05   0.10               740  -0.00211 [-0.00221, -0.00201] (CI != 0; wins L/D=714/26)
              0.05   0.20               740  -0.00313 [-0.00329, -0.00295] (CI != 0; wins L/D=688/52)
              0.10   0.00               740 -0.00091 [-0.00105, -0.00078] (CI != 0; wins L/D=566/174)
              0.10   0.01               740 -0.00092 [-0.00105, -0.00079] (CI != 0; wins L/D=571/169)
              0.10   0.02               740 -0.00096 [-0.00109, -0.00084] (CI != 0; wins L/D=576/164)
              0.10   0.05               740 -0.00118 [-0.00131, -0.00106] (CI != 0; wins L/D=627/113)
              0.10   0.10               740  -0.00190 [-0.00202, -0.00178] (CI != 0; wins L/D=686/54)
              0.10   0.20               740  -0.00395 [-0.00408, -0.00381] (CI != 0; wins L/D=729/11)
```

### Persistence of DMD Noise Advantage (Supported Strictly by Bootstrap CIs)
- `train_noise=0.00`: Global DMD statistically better (`CI > 0`) at σ=`[0.1, 0.2]`; LSTM better (`CI < 0`) at σ=`[0.0, 0.01, 0.02, 0.05]`; inconclusive (`CI spans 0`) at σ=`[]`.
- `train_noise=0.05`: Global DMD statistically better (`CI > 0`) at σ=`[]`; LSTM better (`CI < 0`) at σ=`[0.0, 0.01, 0.02, 0.05, 0.1, 0.2]`; inconclusive (`CI spans 0`) at σ=`[]`.
- `train_noise=0.10`: Global DMD statistically better (`CI > 0`) at σ=`[]`; LSTM better (`CI < 0`) at σ=`[0.0, 0.01, 0.02, 0.05, 0.1, 0.2]`; inconclusive (`CI spans 0`) at σ=`[]`.

## Experiment 4 — Degradation Stage Stratification (`full_run_only` Primary, `all_test_engines` Appendix)

### PRIMARY Cohort (`full_run_only`): Engine & Window Counts per Stage
```text
degradation_stage  n_engines_mean  n_windows_mean
early_degradation           107.0          7886.0
          healthy           107.0          4723.6
 late_degradation           107.0          6034.2
```

### PRIMARY Cohort (`full_run_only`): `rmse_common` at `h=1` and `h=20`
```text
model                     hankel_dmd_global_per_dataset           hankel_dmd_local               linear_trend                       lstm                persistence
horizon degradation_stage                                                                                                                                          
1       early_degradation     0.0206±0.0001 (sk=+0.274)  0.0214±0.0002 (sk=+0.244)  0.0213±0.0002 (sk=+0.247)  0.0203±0.0002 (sk=+0.283)  0.0283±0.0003 (sk=+0.000)
        healthy               0.0206±0.0002 (sk=+0.273)  0.0212±0.0002 (sk=+0.250)  0.0213±0.0002 (sk=+0.247)  0.0203±0.0002 (sk=+0.283)  0.0283±0.0003 (sk=+0.000)
        late_degradation      0.0212±0.0001 (sk=+0.264)  0.0228±0.0001 (sk=+0.206)  0.0217±0.0001 (sk=+0.245)  0.0209±0.0001 (sk=+0.274)  0.0288±0.0001 (sk=+0.000)
20      early_degradation     0.0230±0.0001 (sk=+0.234)  0.0240±0.0002 (sk=+0.200)  0.0254±0.0001 (sk=+0.154)  0.0214±0.0001 (sk=+0.287)  0.0300±0.0002 (sk=+0.000)
        healthy               0.0226±0.0001 (sk=+0.210)  0.0219±0.0001 (sk=+0.234)  0.0250±0.0001 (sk=+0.126)  0.0209±0.0001 (sk=+0.272)  0.0287±0.0002 (sk=+0.000)
        late_degradation      0.0287±0.0006 (sk=+0.317)  0.0356±0.0007 (sk=+0.151)  0.0300±0.0004 (sk=+0.286)  0.0247±0.0004 (sk=+0.411)  0.0420±0.0008 (sk=+0.000)
```

### PRIMARY Cohort (`full_run_only`): Paired 95% Bootstrap CI (`LSTM - Global DMD`, `rmse_common`)
```text
degradation_stage  horizon  n_unique_engines                                                   diff_ci
early_degradation        1               392  -0.00025 [-0.00028, -0.00022] (CI != 0; wins L/D=329/63)
          healthy        1               392  -0.00029 [-0.00032, -0.00026] (CI != 0; wins L/D=320/72)
 late_degradation        1               392 -0.00029 [-0.00035, -0.00023] (CI != 0; wins L/D=267/125)
early_degradation        5               392  -0.00046 [-0.00051, -0.00042] (CI != 0; wins L/D=346/46)
          healthy        5               392  -0.00048 [-0.00054, -0.00044] (CI != 0; wins L/D=338/54)
 late_degradation        5               392  -0.00083 [-0.00097, -0.00071] (CI != 0; wins L/D=305/87)
early_degradation       10               392  -0.00080 [-0.00088, -0.00072] (CI != 0; wins L/D=355/37)
          healthy       10               392  -0.00085 [-0.00093, -0.00078] (CI != 0; wins L/D=359/33)
 late_degradation       10               392  -0.00166 [-0.00191, -0.00145] (CI != 0; wins L/D=316/76)
early_degradation       20               392  -0.00160 [-0.00177, -0.00144] (CI != 0; wins L/D=351/41)
          healthy       20               392  -0.00174 [-0.00191, -0.00158] (CI != 0; wins L/D=370/22)
 late_degradation       20               392  -0.00388 [-0.00431, -0.00346] (CI != 0; wins L/D=331/61)
```

### APPENDIX Cohort (`all_test_engines`, Including Truncated Trajectories): Counts & `rmse_common`
```text
degradation_stage  n_engines_mean  n_windows_mean
early_degradation           185.0         12857.2
          healthy           203.4          9086.8
 late_degradation           148.6          7419.6
```
```text
model                     hankel_dmd_global_per_dataset hankel_dmd_local   linear_trend           lstm    persistence
horizon degradation_stage                                                                                            
1       early_degradation                 0.0205±0.0001    0.0214±0.0001  0.0213±0.0001  0.0203±0.0001  0.0282±0.0003
        healthy                           0.0206±0.0002    0.0212±0.0002  0.0213±0.0002  0.0203±0.0002  0.0283±0.0003
        late_degradation                  0.0210±0.0000    0.0227±0.0001  0.0216±0.0001  0.0208±0.0001  0.0286±0.0001
20      early_degradation                 0.0227±0.0001    0.0238±0.0003  0.0253±0.0002  0.0213±0.0002  0.0299±0.0002
        healthy                           0.0224±0.0002    0.0219±0.0001  0.0249±0.0002  0.0208±0.0001  0.0286±0.0002
        late_degradation                  0.0277±0.0005    0.0345±0.0007  0.0292±0.0004  0.0242±0.0003  0.0406±0.0007
```

## Appendix A — Train-Only Noise Floor & Excess-Error Tables (`±10%` Floor Sensitivity Range)

- **Noise Floor Assumptions (`results/noise_floor_train.csv`):** Additive independent white sensor noise $\varepsilon_t$ around a locally linear trajectory over $w=7$ interior cycles (`Savitzky-Golay polyorder=1`, DoF factor $\sqrt{7/6}$), estimated strictly on TRAIN engines (`seeds 0–4`, `floor ± 10%` sensitivity bounds).
```text
dataset        unit  n_train_engines_mean  floor_smoother  floor_first_diff  floor_low  floor_high
unified        rmse                 991.0         0.07316           0.07328    0.06584     0.08047
unified rmse_common                 991.0         0.02019           0.02032    0.01817     0.02221
  FD001        rmse                 140.0         0.04769           0.04766    0.04293     0.05246
  FD001 rmse_common                 140.0         0.01880           0.01879    0.01692     0.02068
  FD002        rmse                 363.0         0.08298           0.08310    0.07468     0.09128
  FD002 rmse_common                 363.0         0.02058           0.02076    0.01853     0.02264
  FD003        rmse                 140.0         0.04948           0.04949    0.04453     0.05443
  FD003 rmse_common                 140.0         0.01895           0.01897    0.01706     0.02085
  FD004        rmse                 348.0         0.08268           0.08291    0.07441     0.09095
  FD004 rmse_common                 348.0         0.02084           0.02103    0.01876     0.02293
```

### Appendix A1 — Experiment 1 Excess Error & Corrected Excess Slope (`rmse_common`, Dense `floor ± 10%` Bounds)
```text
dataset                         model   floor         excess_h1_range        excess_h20_range        excess_slope_1e3
unified                   persistence 0.02019 0.0202 [0.0179, 0.0220] 0.0255 [0.0237, 0.0269] +0.277 [+0.258, +0.305]
unified                  linear_trend 0.02019 0.0073 [0.0000, 0.0115] 0.0170 [0.0143, 0.0192] +0.510 [+0.406, +0.844]
unified              hankel_dmd_local 0.02019 0.0080 [0.0000, 0.0119] 0.0166 [0.0138, 0.0188] +0.492 [+0.388, +0.840]
unified hankel_dmd_global_per_dataset 0.02019 0.0047 [0.0000, 0.0100] 0.0130 [0.0091, 0.0157] +0.434 [+0.298, +0.665]
unified                          lstm 0.02019 0.0034 [0.0000, 0.0095] 0.0085 [0.0000, 0.0122] +0.277 [+0.000, +0.420]
  FD001                   persistence 0.01880 0.0187 [0.0166, 0.0204] 0.0251 [0.0236, 0.0264] +0.336 [+0.314, +0.368]
  FD001                  linear_trend 0.01880 0.0070 [0.0000, 0.0108] 0.0165 [0.0141, 0.0185] +0.497 [+0.400, +0.817]
  FD001              hankel_dmd_local 0.01880 0.0075 [0.0000, 0.0111] 0.0178 [0.0156, 0.0196] +0.572 [+0.467, +0.913]
  FD001 hankel_dmd_global_per_dataset 0.01880 0.0043 [0.0000, 0.0092] 0.0134 [0.0103, 0.0157] +0.484 [+0.344, +0.706]
  FD001                          lstm 0.01880 0.0041 [0.0000, 0.0092] 0.0089 [0.0024, 0.0121] +0.263 [+0.043, +0.440]
  FD002                   persistence 0.02058 0.0207 [0.0184, 0.0226] 0.0252 [0.0234, 0.0268] +0.239 [+0.222, +0.263]
  FD002                  linear_trend 0.02058 0.0074 [0.0000, 0.0116] 0.0169 [0.0140, 0.0191] +0.507 [+0.400, +0.841]
  FD002              hankel_dmd_local 0.02058 0.0082 [0.0000, 0.0122] 0.0158 [0.0127, 0.0182] +0.446 [+0.345, +0.785]
  FD002 hankel_dmd_global_per_dataset 0.02058 0.0048 [0.0000, 0.0102] 0.0127 [0.0085, 0.0155] +0.424 [+0.286, +0.651]
  FD002                          lstm 0.02058 0.0034 [0.0000, 0.0096] 0.0085 [0.0000, 0.0124] +0.308 [+0.000, +0.419]
  FD003                   persistence 0.01895 0.0188 [0.0166, 0.0205] 0.0250 [0.0235, 0.0263] +0.327 [+0.305, +0.358]
  FD003                  linear_trend 0.01895 0.0071 [0.0000, 0.0109] 0.0165 [0.0140, 0.0184] +0.486 [+0.391, +0.790]
  FD003              hankel_dmd_local 0.01895 0.0075 [0.0000, 0.0111] 0.0169 [0.0145, 0.0188] +0.525 [+0.421, +0.856]
  FD003 hankel_dmd_global_per_dataset 0.01895 0.0048 [0.0000, 0.0096] 0.0134 [0.0103, 0.0158] +0.454 [+0.325, +0.681]
  FD003                          lstm 0.01895 0.0043 [0.0000, 0.0093] 0.0081 [0.0000, 0.0115] +0.213 [+0.000, +0.339]
  FD004                   persistence 0.02084 0.0208 [0.0185, 0.0227] 0.0260 [0.0242, 0.0276] +0.270 [+0.251, +0.298]
  FD004                  linear_trend 0.02084 0.0076 [0.0000, 0.0118] 0.0176 [0.0148, 0.0198] +0.527 [+0.420, +0.868]
  FD004              hankel_dmd_local 0.02084 0.0083 [0.0000, 0.0123] 0.0169 [0.0139, 0.0192] +0.485 [+0.382, +0.846]
  FD004 hankel_dmd_global_per_dataset 0.02084 0.0050 [0.0000, 0.0104] 0.0129 [0.0086, 0.0157] +0.409 [+0.279, +0.645]
  FD004                          lstm 0.02084 0.0030 [0.0000, 0.0096] 0.0084 [0.0000, 0.0124] +0.289 [+0.000, +0.419]
```

### Appendix A2 — Experiment 1 Normalized `rmse` Summary (`h=1, 20`)
```text
dataset                         model  rmse_h1  rmse_h20  skill_h20  excess_h1  excess_h20  excess_slope_mean
unified                   persistence  0.10222   0.10918    0.00000    0.07140     0.08105            0.00050
unified                  linear_trend  0.07744   0.09260    0.15187    0.02541     0.05677            0.00165
unified              hankel_dmd_local  0.07760   0.08496    0.22183    0.02588     0.04321            0.00106
unified hankel_dmd_global_per_dataset  0.07358   0.07864    0.27978    0.00785     0.02884            0.00115
unified                          lstm  0.07317   0.07580    0.30573    0.00156     0.01986            0.00096
  FD001                   persistence  0.06720   0.07461    0.00000    0.04733     0.05737            0.00051
  FD001                  linear_trend  0.05087   0.06127    0.17876    0.01769     0.03846            0.00109
  FD001              hankel_dmd_local  0.05103   0.06067    0.18684    0.01813     0.03750            0.00110
  FD001 hankel_dmd_global_per_dataset  0.04842   0.05318    0.28718    0.00836     0.02353            0.00081
  FD001                          lstm  0.04840   0.05067    0.32088    0.00824     0.01710            0.00050
  FD002                   persistence  0.11616   0.12256    0.00000    0.08128     0.09020            0.00047
  FD002                  linear_trend  0.08797   0.10479    0.14500    0.02922     0.06400            0.00185
  FD002              hankel_dmd_local  0.08824   0.09461    0.22802    0.03002     0.04546            0.00101
  FD002 hankel_dmd_global_per_dataset  0.08345   0.08833    0.27927    0.00884     0.03029            0.00124
  FD002                          lstm  0.08301   0.08592    0.29893    0.00245     0.02231            0.00112
  FD003                   persistence  0.06910   0.07733    0.00000    0.04823     0.05942            0.00058
  FD003                  linear_trend  0.05245   0.06371    0.17608    0.01741     0.04013            0.00120
  FD003              hankel_dmd_local  0.05254   0.06100    0.21109    0.01767     0.03568            0.00106
  FD003 hankel_dmd_global_per_dataset  0.05027   0.05558    0.28125    0.00888     0.02531            0.00088
  FD003                          lstm  0.05012   0.05200    0.32750    0.00799     0.01600            0.00036
  FD004                   persistence  0.11613   0.12297    0.00000    0.08155     0.09103            0.00049
  FD004                  linear_trend  0.08799   0.10504    0.14579    0.03010     0.06479            0.00182
  FD004              hankel_dmd_local  0.08806   0.09505    0.22706    0.03030     0.04689            0.00099
  FD004 hankel_dmd_global_per_dataset  0.08351   0.08878    0.27800    0.01175     0.03235            0.00105
  FD004                          lstm  0.08287   0.08568    0.30323    0.00565     0.02248            0.00088
```

### Appendix A3 — Experiment 2 Excess Error (`h=20`, `[excess_low, excess_high]` ±10% Floor Range)
```text
model                        hankel_dmd_global                     lstm
series  pct n_eng_int                                                  
frozen  5   52         0.0144 [0.0111, 0.0169]  0.0146 [0.0113, 0.0170]
        10  98         0.0136 [0.0099, 0.0162]  0.0119 [0.0075, 0.0148]
        25  251        0.0131 [0.0093, 0.0158]  0.0107 [0.0054, 0.0139]
        50  496        0.0130 [0.0092, 0.0157]  0.0100 [0.0037, 0.0133]
        75  747        0.0130 [0.0091, 0.0157]  0.0093 [0.0005, 0.0128]
        100 991        0.0130 [0.0091, 0.0157]  0.0085 [0.0000, 0.0122]
retuned 5   52         0.0138 [0.0103, 0.0164]  0.0132 [0.0094, 0.0159]
        10  98         0.0135 [0.0098, 0.0161]  0.0117 [0.0072, 0.0147]
        25  251        0.0131 [0.0092, 0.0158]  0.0107 [0.0054, 0.0139]
        50  496        0.0131 [0.0092, 0.0158]  0.0097 [0.0029, 0.0131]
        75  747        0.0130 [0.0092, 0.0157]  0.0087 [0.0000, 0.0124]
        100 991        0.0130 [0.0091, 0.0157]  0.0083 [0.0000, 0.0121]
```

### Appendix A4 — Experiment 4 Full-Run Excess Error (`h=1, 20`, `[excess_low, excess_high]` ±10% Floor Range)
```text
model                     hankel_dmd_global_per_dataset         hankel_dmd_local             linear_trend                     lstm              persistence
horizon degradation_stage                                                                                                                                  
1       early_degradation       0.0039 [0.0000, 0.0096]  0.0071 [0.0000, 0.0113]  0.0069 [0.0000, 0.0112]  0.0023 [0.0000, 0.0091]  0.0199 [0.0176, 0.0217]
        healthy                 0.0039 [0.0000, 0.0096]  0.0065 [0.0000, 0.0110]  0.0068 [0.0000, 0.0111]  0.0019 [0.0000, 0.0090]  0.0198 [0.0175, 0.0217]
        late_degradation        0.0064 [0.0000, 0.0109]  0.0107 [0.0053, 0.0138]  0.0080 [0.0000, 0.0119]  0.0054 [0.0000, 0.0103]  0.0205 [0.0183, 0.0223]
20      early_degradation       0.0110 [0.0059, 0.0140]  0.0129 [0.0090, 0.0157]  0.0154 [0.0122, 0.0177]  0.0070 [0.0000, 0.0112]  0.0222 [0.0201, 0.0238]
        healthy                 0.0102 [0.0043, 0.0135]  0.0086 [0.0000, 0.0123]  0.0148 [0.0116, 0.0172]  0.0052 [0.0000, 0.0102]  0.0203 [0.0181, 0.0222]
        late_degradation        0.0203 [0.0181, 0.0222]  0.0294 [0.0279, 0.0306]  0.0221 [0.0201, 0.0238]  0.0142 [0.0108, 0.0167]  0.0368 [0.0356, 0.0378]
```

## Appendix B — Floor-Dependent Legacy Log-RMSE Growth Slopes
- **Floor-Dependent Note:** Raw `log(RMSE)` slopes are dominated by the 1-step white noise floor and retained solely as a floor-dependent appendix.
```text
dataset      metric                         model  floor_dependent_log_slope_1e3  floor_dependent_pct_growth_per_step
unified        rmse                   persistence                         3.4124                               0.3418
unified        rmse                  linear_trend                         9.4416                               0.9486
unified        rmse              hankel_dmd_local                         5.2595                               0.5273
unified        rmse hankel_dmd_global_per_dataset                         3.4648                               0.3471
unified        rmse                          lstm                         1.8598                               0.1862
  FD001        rmse                   persistence                         5.3554                               0.5370
  FD001        rmse                  linear_trend                         9.7204                               0.9768
  FD001        rmse              hankel_dmd_local                         9.6406                               0.9687
  FD001        rmse hankel_dmd_global_per_dataset                         4.8928                               0.4905
  FD001        rmse                          lstm                         2.3785                               0.2381
  FD002        rmse                   persistence                         2.8119                               0.2816
  FD002        rmse                  linear_trend                         9.3151                               0.9359
  FD002        rmse              hankel_dmd_local                         4.3250                               0.4334
  FD002        rmse hankel_dmd_global_per_dataset                         3.1188                               0.3124
  FD002        rmse                          lstm                         1.9805                               0.1982
  FD003        rmse                   persistence                         5.8151                               0.5832
  FD003        rmse                  linear_trend                        10.1006                               1.0152
  FD003        rmse              hankel_dmd_local                         8.2791                               0.8313
  FD003        rmse hankel_dmd_global_per_dataset                         5.1488                               0.5162
  FD003        rmse                          lstm                         1.8753                               0.1877
  FD004        rmse                   persistence                         2.9480                               0.2952
  FD004        rmse                  linear_trend                         9.3433                               0.9387
  FD004        rmse              hankel_dmd_local                         4.3439                               0.4353
  FD004        rmse hankel_dmd_global_per_dataset                         3.0447                               0.3049
  FD004        rmse                          lstm                         1.6045                               0.1606
unified rmse_common                   persistence                         6.8203                               0.6844
unified rmse_common                  linear_trend                        10.8881                               1.0948
unified rmse_common              hankel_dmd_local                        10.3683                               1.0422
unified rmse_common hankel_dmd_global_per_dataset                         7.6362                               0.7665
unified rmse_common                          lstm                         3.4860                               0.3492
  FD001 rmse_common                   persistence                         8.8457                               0.8885
  FD001 rmse_common                  linear_trend                        11.5549                               1.1622
  FD001 rmse_common              hankel_dmd_local                        13.5168                               1.3609
  FD001 rmse_common hankel_dmd_global_per_dataset                         9.5498                               0.9596
  FD001 rmse_common                          lstm                         4.0987                               0.4107
  FD002 rmse_common                   persistence                         5.7743                               0.5791
  FD002 rmse_common                  linear_trend                        10.4862                               1.0541
  FD002 rmse_common              hankel_dmd_local                         8.9824                               0.9023
  FD002 rmse_common hankel_dmd_global_per_dataset                         7.1312                               0.7157
  FD002 rmse_common                          lstm                         3.5923                               0.3599
  FD003 rmse_common                   persistence                         8.5393                               0.8576
  FD003 rmse_common                  linear_trend                        11.1993                               1.1262
  FD003 rmse_common              hankel_dmd_local                        12.0424                               1.2115
  FD003 rmse_common hankel_dmd_global_per_dataset                         8.9933                               0.9034
  FD003 rmse_common                          lstm                         2.9694                               0.2974
  FD004 rmse_common                   persistence                         6.4472                               0.6468
  FD004 rmse_common                  linear_trend                        10.9284                               1.0988
  FD004 rmse_common              hankel_dmd_local                         9.8994                               0.9949
  FD004 rmse_common hankel_dmd_global_per_dataset                         6.8928                               0.6917
  FD004 rmse_common                          lstm                         3.3413                               0.3347
```

## Where DMD wins, where LSTM wins, where neither beats persistence (Interval-Backed Only)

- Only comparisons whose 95% paired engine bootstrap CI excludes zero (`ci_excludes_zero == True`) are reported as wins; ties are explicitly noted where the CI spans zero (`p < 1e-4` threshold notation applied if any test statistics are summarized).
- **Horizon & Full-Data (`Exp 1 & 2`):** `first fraction CI excludes zero: 10% (~98 eng, LSTM < Global DMD)` (frozen) / `first fraction CI excludes zero: 5% (~52 eng, LSTM < Global DMD)` (retuned).
- **Noise Robustness (`Exp 3`):** See bootstrap-CI persistence list above for exact test-`σ` thresholds where DMD vs LSTM holds under `train clean`, `0.05`, and `0.10`.

## Validity and Limitations

1. **Irreducible Floor Model:** The Savitzky-Golay (`window=7, polyorder=1`) noise floor assumes additive white noise over locally linear drift across 7 cycles; actual degradation curvature near end-of-life can absorb slightly more variance, motivating the reported `±10%` floor sensitivity range on every excess error and slope.
2. **Exp 2 Seed Coverage & Retuning Grid Cost:** Fractions `<=25%` use 15 stratified seeds while `>=50%` use seeds `0–4`; retuning evaluates an 18-config LSTM grid and Global DMD `q×rank×reg×scope` grid strictly on VAL engines, keeping tuning wall-time strictly separated from winner fit time and never reading test engines during tuning.
3. **Exp 3 Target Cleanliness Assumption:** Test-time and train-time Gaussian noise corrupt input windows only while forecasting targets remain clean; this isolates filtering robustness vs raw persistence (`RMSE_pers` rises directly with `√(2)σ` when noise corrupts inputs while predicting clean future steps).
4. **Exp 4 Truncated-Engine Coverage:** `all_test_engines` includes truncated test trajectories that rarely enter late degradation (`>=0.66`), making `full_run_only` the unbiased primary cohort for comparing healthy vs late-life performance.
5. **Correlated Cross-Seed Partitions:** Random engine splits (`0–14` / `0–4`) draw overlapping engines from the same 1,416 C-MAPSS units; bootstrap confidence intervals resample strictly over unique held-out test engines after averaging seeds per engine.

## Runtimes

- Recorded per script run.

## Figures

- `exp1_horizon_growth.png`
- `exp2_training_fraction.png`
- `exp3_noise_sensitivity.png`
- `exp4_stage_full_run_only.png` (primary)
- `exp4_stage_all_test_engines.png` (appendix)

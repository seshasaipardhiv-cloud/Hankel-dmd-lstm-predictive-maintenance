# Stage 7A Diagnostics: Experiments 1–4 (Held-Out Test Engines)

- **Git Commit:** `a803923cf438d14237dfd606b5791fc186f17c9e`
- **Frozen Config SHA-256:** `59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e`
- **Hyperparameter Freeze Limitation:** All model hyperparameters remain strictly frozen at their `pre-test-freeze` values (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`), even when retraining on smaller training subsets (Exp 2) or noisy inputs (Exp 3 `--train_noise`).

## Experiment 1 — Forecast Horizon Error Growth (`h = 1..20`)

```text
dataset                         model  rmse_h1_mean  rmse_h20_mean  rmse_ratio_h20_over_h1 slope_1e3  pct_growth_per_step first_loss_horizon_note
unified                   persistence        0.1022         0.1092                  1.0681      3.41               0.3418               reference
unified                  linear_trend        0.0774         0.0926                  1.1957      9.44               0.9486             never (>20)
unified              hankel_dmd_local        0.0776         0.0850                  1.0949      5.26               0.5273             never (>20)
unified hankel_dmd_global_per_dataset        0.0736         0.0786                  1.0688      3.46               0.3471             never (>20)
unified                          lstm        0.0732         0.0758                  1.0360      1.86               0.1862             never (>20)
  FD001                   persistence        0.0672         0.0746                  1.1103      5.36               0.5370               reference
  FD001                  linear_trend        0.0509         0.0613                  1.2045      9.72               0.9768             never (>20)
  FD001              hankel_dmd_local        0.0510         0.0607                  1.1890      9.64               0.9687             never (>20)
  FD001 hankel_dmd_global_per_dataset        0.0484         0.0532                  1.0983      4.89               0.4905             never (>20)
  FD001                          lstm        0.0484         0.0507                  1.0468      2.38               0.2381             never (>20)
  FD002                   persistence        0.1162         0.1226                  1.0551      2.81               0.2816               reference
  FD002                  linear_trend        0.0880         0.1048                  1.1911      9.32               0.9359             never (>20)
  FD002              hankel_dmd_local        0.0882         0.0946                  1.0722      4.32               0.4334             never (>20)
  FD002 hankel_dmd_global_per_dataset        0.0834         0.0883                  1.0585      3.12               0.3124             never (>20)
  FD002                          lstm        0.0830         0.0859                  1.0351      1.98               0.1982             never (>20)
  FD003                   persistence        0.0691         0.0773                  1.1191      5.82               0.5832               reference
  FD003                  linear_trend        0.0525         0.0637                  1.2146     10.10               1.0152             never (>20)
  FD003              hankel_dmd_local        0.0525         0.0610                  1.1611      8.28               0.8313             never (>20)
  FD003 hankel_dmd_global_per_dataset        0.0503         0.0556                  1.1056      5.15               0.5162             never (>20)
  FD003                          lstm        0.0501         0.0520                  1.0376      1.88               0.1877             never (>20)
  FD004                   persistence        0.1161         0.1230                  1.0589      2.95               0.2952               reference
  FD004                  linear_trend        0.0880         0.1050                  1.1938      9.34               0.9387             never (>20)
  FD004              hankel_dmd_local        0.0881         0.0950                  1.0794      4.34               0.4353             never (>20)
  FD004 hankel_dmd_global_per_dataset        0.0835         0.0888                  1.0632      3.04               0.3049             never (>20)
  FD004                          lstm        0.0829         0.0857                  1.0339      1.60               0.1606             never (>20)
```

- **Main Finding:** On Unified test engines, per-step log-RMSE growth rates rank (slowest to fastest): `lstm` (`+0.19%/cyc`), `persistence` (`+0.34%/cyc`), `hankel_dmd_global_per_dataset` (`+0.35%/cyc`), `hankel_dmd_local` (`+0.53%/cyc`), `linear_trend` (`+0.95%/cyc`). Lowest `h=20` RMSE: `lstm` (`0.0758`). No model crosses above `Persistence` at `h=1..20` on any dataset.
- **Caveat:** Unified `h=1..20` curves aggregate Stage 6 held-out test partitions.

## Experiment 2 — Training-Set Size Learning Curve (`5%..100%` Nested Subsets)

### Cumulative Mean Normalized RMSE (`rmse_cum20` ± SD)
```text
model               hankel_dmd_global_per_dataset             lstm
pct n_train_engines                                               
5   52                            0.0762 ± 0.0007  0.0770 ± 0.0011
10  98                            0.0759 ± 0.0006  0.0755 ± 0.0006
25  251                           0.0757 ± 0.0006  0.0750 ± 0.0005
50  496                           0.0756 ± 0.0006  0.0746 ± 0.0005
75  747                           0.0756 ± 0.0006  0.0744 ± 0.0006
100 991                           0.0755 ± 0.0006  0.0741 ± 0.0006
```

### Zero-Training-Engine Flat Reference Models (`rmse_cum20`)
```text
           model  rmse_mean  rmse_std
hankel_dmd_local    0.07965   0.00061
    linear_trend    0.08408   0.00058
     persistence    0.10470   0.00075
```

### LSTM vs DMD Crossover Table (`rmse_cum20`, `rmse h=1`, `rmse h=20`)
```text
  metric  horizon  pct  n_train_engines  lstm_mean  global_dmd_mean  local_dmd_ref  diff_lstm_minus_global  lstm_beats_global_dmd  lstm_beats_local_dmd                               git_commit                                                      config_hash
rmse_cum       20    5               52    0.07703          0.07623        0.07965                 0.00080                  False                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
rmse_cum       20   10               98    0.07552          0.07592        0.07965                -0.00040                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
rmse_cum       20   25              251    0.07496          0.07565        0.07965                -0.00069                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
rmse_cum       20   50              496    0.07460          0.07557        0.07965                -0.00097                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
rmse_cum       20   75              747    0.07441          0.07555        0.07965                -0.00114                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
rmse_cum       20  100              991    0.07409          0.07555        0.07965                -0.00146                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse        1    5               52    0.07533          0.07427        0.07760                 0.00106                  False                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse        1   10               98    0.07396          0.07397        0.07760                -0.00001                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse        1   25              251    0.07358          0.07371        0.07760                -0.00012                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse        1   50              496    0.07341          0.07362        0.07760                -0.00020                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse        1   75              747    0.07338          0.07359        0.07760                -0.00021                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse        1  100              991    0.07317          0.07358        0.07760                -0.00040                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse       20    5               52    0.08000          0.07970        0.08496                 0.00030                  False                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse       20   10               98    0.07825          0.07922        0.08496                -0.00097                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse       20   25              251    0.07745          0.07878        0.08496                -0.00133                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse       20   50              496    0.07685          0.07867        0.08496                -0.00183                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse       20   75              747    0.07637          0.07863        0.08496                -0.00226                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
    rmse       20  100              991    0.07580          0.07864        0.08496                -0.00283                   True                  True a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
```

- **Main Finding:** On `rmse_cum20`, LSTM beats Global DMD starting at `10%` (`98` engines: `0.0755` vs `0.0759`), and overtakes Local DMD starting at `5%` (`52` engines). At 100% training data, Global DMD fits in `0.69s` vs `78.06s` for LSTM.
- **Caveats:** Stage 2 KMeans regimes and per-(regime, sensor) min-max scalers were held fixed from the seed's full TRAIN split so test targets stay on identical scale across nested subsets; LSTM hyperparameters were not re-tuned for small subsets.

## Experiment 3 — Input Sensor Noise Sensitivity (`σ ∈ {0..0.20}`)

### Stage 2 Inherent Within-Engine First-Difference Noise Context (Default 12 Sensors)
```text
dataset  n_sensors  diff_noise_mean  diff_noise_median  diff_noise_min  diff_noise_max  implied_sigma_mean  implied_sigma_median                               git_commit                                                      config_hash
  FD001         12           0.0676             0.0781          0.0225          0.1103              0.0478                0.0552 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
  FD002         12           0.1182             0.1217          0.0317          0.2209              0.0836                0.0861 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
  FD003         12           0.0734             0.0798          0.0232          0.1102              0.0519                0.0564 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
  FD004         12           0.1178             0.1217          0.0325          0.2159              0.0833                0.0861 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
```

### Horizon `h=20` Normalized RMSE vs Added Test Input Noise `σ`
```text
sigma                                     0.00             0.01             0.02             0.05             0.10             0.20
model                                                                                                                              
hankel_dmd_global_per_dataset  0.0786 ± 0.0006  0.0787 ± 0.0006  0.0788 ± 0.0006  0.0796 ± 0.0006  0.0821 ± 0.0006  0.0907 ± 0.0007
hankel_dmd_local               0.0850 ± 0.0008  0.0851 ± 0.0008  0.0853 ± 0.0008  0.0871 ± 0.0008  0.0926 ± 0.0008  0.1103 ± 0.0006
linear_trend                   0.0926 ± 0.0008  0.0930 ± 0.0008  0.0943 ± 0.0008  0.1020 ± 0.0008  0.1229 ± 0.0008  0.1806 ± 0.0008
lstm                           0.0758 ± 0.0006  0.0759 ± 0.0006  0.0761 ± 0.0006  0.0776 ± 0.0007  0.0822 ± 0.0009  0.0975 ± 0.0035
persistence                    0.1092 ± 0.0009  0.1098 ± 0.0009  0.1116 ± 0.0008  0.1226 ± 0.0009  0.1524 ± 0.0009  0.2318 ± 0.0008
```

### Horizon `h=20` Relative Degradation `RMSE(σ) / RMSE(0)`
```text
sigma                            0.00    0.01    0.02    0.05    0.10    0.20
model                                                                        
hankel_dmd_global_per_dataset  1.000×  1.001×  1.002×  1.012×  1.045×  1.153×
hankel_dmd_local               1.000×  1.001×  1.004×  1.025×  1.090×  1.299×
linear_trend                   1.000×  1.005×  1.018×  1.101×  1.328×  1.951×
lstm                           1.000×  1.001×  1.004×  1.024×  1.085×  1.286×
persistence                    1.000×  1.006×  1.022×  1.123×  1.396×  2.123×
```

### Monotonicity / Anomaly Audit (Decreases as `σ` Grows)
```text
None (strictly monotonic across all models and horizons).
```

### Optional Secondary Ablation (`--train_noise` = 0.05 on Train Inputs Only)

```text
    train_regime  eval_sigma                         model metric  horizon  n_seeds  rmse_mean  rmse_std                               git_commit                                                      config_hash
noisy_sigma_0.05        0.00 hankel_dmd_global_per_dataset   rmse        1        5    0.07356   0.00061 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05 hankel_dmd_global_per_dataset   rmse        1        5    0.07426   0.00057 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20 hankel_dmd_global_per_dataset   rmse        1        5    0.08259   0.00070 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00 hankel_dmd_global_per_dataset   rmse        5        5    0.07405   0.00051 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05 hankel_dmd_global_per_dataset   rmse        5        5    0.07480   0.00050 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20 hankel_dmd_global_per_dataset   rmse        5        5    0.08382   0.00058 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00 hankel_dmd_global_per_dataset   rmse       10        5    0.07502   0.00072 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05 hankel_dmd_global_per_dataset   rmse       10        5    0.07586   0.00070 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20 hankel_dmd_global_per_dataset   rmse       10        5    0.08560   0.00079 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00 hankel_dmd_global_per_dataset   rmse       20        5    0.07846   0.00063 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05 hankel_dmd_global_per_dataset   rmse       20        5    0.07937   0.00060 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20 hankel_dmd_global_per_dataset   rmse       20        5    0.09012   0.00074 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00                          lstm   rmse        1        5    0.07320   0.00061 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05                          lstm   rmse        1        5    0.07359   0.00060 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20                          lstm   rmse        1        5    0.07878   0.00067 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00                          lstm   rmse        5        5    0.07341   0.00049 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05                          lstm   rmse        5        5    0.07383   0.00048 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20                          lstm   rmse        5        5    0.07954   0.00048 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00                          lstm   rmse       10        5    0.07400   0.00067 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05                          lstm   rmse       10        5    0.07449   0.00066 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20                          lstm   rmse       10        5    0.08100   0.00074 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.00                          lstm   rmse       20        5    0.07640   0.00054 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.05                          lstm   rmse       20        5    0.07705   0.00056 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
noisy_sigma_0.05        0.20                          lstm   rmse       20        5    0.08572   0.00105 a803923cf438d14237dfd606b5791fc186f17c9e 59cd6cb871d87185565e0b7eca8e3cab3bbe37c31d25c4de4058876607d3231e
```

- **Main Finding:** At maximum tested noise `σ=0.20` (`h=20`), model ranking (lowest to highest RMSE): `hankel_dmd_global_per_dataset` (`0.0907`, `1.15×`), `lstm` (`0.0975`, `1.29×`), `hankel_dmd_local` (`0.1103`, `1.30×`), `linear_trend` (`0.1806`, `1.95×`), `persistence` (`0.2318`, `2.12×`).
- **Caveat:** Noise is injected independently per sample in normalized `[0, 1]` units while targets remain clean.

## Experiment 4 — Degradation Stage Stratification (`<0.33`, `0.33–0.66`, `>=0.66`)

### Engine & Window Counts per Stage
```text
         variant degradation_stage  n_engines_mean  n_windows_mean
all_test_engines early_degradation           185.0         12857.2
all_test_engines           healthy           203.4          9086.8
all_test_engines  late_degradation           148.6          7419.6
   full_run_only early_degradation           107.0          7886.0
   full_run_only           healthy           107.0          4723.6
   full_run_only  late_degradation           107.0          6034.2
```

### Horizon `h=1` Normalized RMSE by Stage
```text
model                              hankel_dmd_global_per_dataset hankel_dmd_local     linear_trend             lstm      persistence
variant          degradation_stage                                                                                                  
all_test_engines early_degradation               0.0728 ± 0.0007  0.0765 ± 0.0006  0.0767 ± 0.0006  0.0724 ± 0.0006  0.1011 ± 0.0008
                 healthy                         0.0730 ± 0.0006  0.0763 ± 0.0006  0.0768 ± 0.0006  0.0726 ± 0.0006  0.1012 ± 0.0008
                 late_degradation                0.0747 ± 0.0010  0.0800 ± 0.0011  0.0784 ± 0.0012  0.0744 ± 0.0010  0.1028 ± 0.0019
full_run_only    early_degradation               0.0735 ± 0.0004  0.0773 ± 0.0004  0.0774 ± 0.0004  0.0731 ± 0.0003  0.1023 ± 0.0006
                 healthy                         0.0732 ± 0.0007  0.0766 ± 0.0009  0.0770 ± 0.0008  0.0728 ± 0.0007  0.1016 ± 0.0009
                 late_degradation                0.0750 ± 0.0004  0.0804 ± 0.0005  0.0786 ± 0.0005  0.0746 ± 0.0004  0.1034 ± 0.0008
```

### Horizon `h=20` Normalized RMSE by Stage
```text
model                              hankel_dmd_global_per_dataset hankel_dmd_local     linear_trend             lstm      persistence
variant          degradation_stage                                                                                                  
all_test_engines early_degradation               0.0760 ± 0.0007  0.0806 ± 0.0010  0.0905 ± 0.0010  0.0741 ± 0.0007  0.1043 ± 0.0008
                 healthy                         0.0753 ± 0.0006  0.0771 ± 0.0008  0.0895 ± 0.0010  0.0733 ± 0.0007  0.1020 ± 0.0008
                 late_degradation                0.0861 ± 0.0009  0.1009 ± 0.0007  0.0983 ± 0.0008  0.0810 ± 0.0011  0.1249 ± 0.0014
full_run_only    early_degradation               0.0769 ± 0.0005  0.0816 ± 0.0006  0.0913 ± 0.0005  0.0749 ± 0.0005  0.1054 ± 0.0006
                 healthy                         0.0759 ± 0.0005  0.0775 ± 0.0007  0.0902 ± 0.0008  0.0737 ± 0.0005  0.1025 ± 0.0008
                 late_degradation                0.0879 ± 0.0010  0.1037 ± 0.0007  0.0998 ± 0.0006  0.0820 ± 0.0007  0.1278 ± 0.0012
```

- **Main Finding:** At `h=20` (`all_test_engines`), stage winners are: early_degradation: `lstm` (`0.0741`), healthy: `lstm` (`0.0733`), late_degradation: `lstm` (`0.0810`).
- **Caveat:** Truncated test engines terminate before failure, contributing primarily `healthy` and `early_degradation` windows while `full_run_only` supplies nearly all `late_degradation` (`>=0.66`) coverage.

## Where DMD wins, where LSTM wins, where neither beats persistence

- **Where LSTM wins:** Wins across all degradation stages at `h=20` (early_degradation: `lstm` (`0.0741`), healthy: `lstm` (`0.0733`), late_degradation: `lstm` (`0.0810`)), exhibits the slowest horizon growth rate (`+0.19%/cyc`), and improves monotonically with training-data size (LSTM beats Global DMD starting at `10%` (`98` engines: `0.0755` vs `0.0759`)).
- **Where DMD wins:** `Global Hankel-DMD` fits in `0.69s` vs `78.06s` (`112.6×` faster fit with zero learned gradient parameters) and competes tightly at short horizons (`h=1`) and low training-data fractions.
- **Where neither beats persistence:** On clean trajectories (`Exp 1`: none; all evaluated models beat `Persistence` across `h=1..20`) and across all three degradation stages (`Exp 4`: none; all models beat `Persistence` across every stage). Under heavy added test noise (`Exp 3`): all evaluated models remain below `Persistence` up to σ=0.20.

## Runtimes

- `exp1_horizon`: `0.54s`
- `exp2_training_fraction`: `1324.55s`
- `exp3_noise (+train_noise)`: `1178.14s`
- `exp4_stage`: `475.98s`

## Figures

- `exp1_horizon_growth.png`
- `exp2_training_fraction.png`
- `exp3_noise_sensitivity.png`
- `exp4_stage_all_test_engines.png`
- `exp4_stage_full_run_only.png`

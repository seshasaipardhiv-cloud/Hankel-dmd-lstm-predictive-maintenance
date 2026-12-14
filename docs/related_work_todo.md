# Related Work Verification Checklist (`TODO` Before Manuscript Submission)

> **Policy:** No bibliographic details (page numbers, DOIs, exact publication years, or full author rosters) should enter the paper without verifying them directly against publisher metadata or Google Scholar / Semantic Scholar. All unverified details below are explicitly flagged `[TODO: verify]`.

---

## 1. Benchmark Datasets (C-MAPSS & N-CMAPSS)

- [ ] **NASA C-MAPSS ("Turbofan Engine Degradation Simulation Data Set")**
  - Verify original PHM / IEEE paper by Saxena, Goebel, Simon, Eklund (`[TODO: verify exact title, conference/proceedings details, year (expected 2008), and DOI]`).
  - Cross-check official NASA Prognostics Data Repository landing page URL and dataset version/license terms (`data/raw/SOURCE.md` records downloaded archive provenance).
  - Verify classical 14-sensor informative subset references on `FD001` (`sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21`) and operating-regime clustering literature for `FD002`/`FD004` (`[TODO: verify earliest papers establishing the 6 operating regimes and 14-sensor set]`).
- [ ] **NASA N-CMAPSS ("Turbofan Engine Degradation Simulation Data Set-2")**
  - Known seed reference from project specification: Arias Chao et al., *Data* 2021, 6(1), 5 (`[TODO: verify complete author list, exact title, MDPI DOI, and NASA PCoE archive hash if mirrored later]`).

---

## 2. Dynamic Mode Decomposition, Exact DMD, & Hankel / Delay Embeddings

- [ ] **Original DMD Formulation** — Schmid (`[TODO: verify exact J. Fluid Mech. citation, title, year, volume, pages, DOI]`).
- [ ] **Exact DMD & Snapshot SVD Operators** — Tu, Rowley, Luchtenburg, Brunton, Kutz (`[TODO: verify Journal of Computational Dynamics citation, year, volume, DOI]`), defining exact $A_X = X' V \Sigma^{-1} W$ / $\tilde{A} = U^T X' V \Sigma^{-1}$ used in `src/models/hankel_dmd.py`.
- [ ] **Hankel Delay Coordinates & Ergodic Koopman Theory** — Arbabi & Mezić (`[TODO: verify SIAM J. Appl. Dyn. Syst. citation, title, year, DOI]`) and Brunton, Brunton, Proctor, Kaiser, Kutz ("HAVOK" / intermittent chaotic forcing via delay coordinates — `[TODO: verify Nature Communications citation, year, DOI]`).
- [ ] **Global / Pooled Hankel-DMD & Regularized / Stabilized DMD** — Verify literature on Tikhonov/ridge-regularized DMD and eigenvalue modulus stabilization (`|\lambda| \le 1`) for noisy multivariate state-space forecasting (`[TODO: verify references]`).

---

## 3. DMD vs LSTM Comparative Studies Across Domains

- [ ] **Hankel-DMD / Koopman vs LSTM for Fluid, Climate, or Engineered Dynamical Forecasting**
  - Search & verify controlled empirical comparisons of linear delay-coordinate Koopman/Hankel-DMD operators against LSTMs on short-to-medium multi-step sensor prediction (`[TODO: verify papers in power grids, structural health monitoring, aero/fluid surrogates, and energy load forecasting]`).
- [ ] **Data-Efficiency & Noise-Robustness Comparisons**
  - Verify studies examining small-sample vs large-sample crossovers and Gaussian input-noise amplification vs low-rank SVD denoising between DMD/Koopman and recurrent neural networks (`[TODO: verify exact references]`).

---

## 4. DMD-Based Prognostics & PCA Health Indicators

- [ ] **DMD / Koopman in Predictive Maintenance & Machine Prognostics**
  - Search & verify prior uses of DMD, extended DMD, or Koopman spectral modes on bearings, rotating equipment, turbofan telemetry, or battery degradation (`[TODO: verify author names, venues, years, DOIs]`).
- [ ] **C-MAPSS Direct Multivariate Sensor Forecasting vs Direct RUL Prediction**
  - Distinguish end-to-end RUL regression benchmarks on `C-MAPSS` from our multi-step multivariate sensor forecasting protocol (`window_len=30, horizon=20`), noting explicitly that published C-MAPSS RUL leaderboards use truncated test engines for final-cycle RUL scoring (`[TODO: verify representative RUL survey papers]`).
- [ ] **Health Indicator Monotonicity, Trendability, & Early Warning Thresholds**
  - Verify classical PHM prognostics HI metrics (Coble / Hines / Lei et al. formulas for monotonicity and trendability, PCA-based HI construction, and healthy false-alarm vs lead-time calibration protocols — `[TODO: verify exact citations, years, and DOIs]`).

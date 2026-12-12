# C-MAPSS Raw Dataset Provenance

## Tier A: NASA C-MAPSS (`CMAPSSData.zip`)

- **Dataset:** Turbofan Engine Degradation Simulation Data Set (NASA C-MAPSS)
- **Download Source:** NASA Open Data Portal (official legacy archive)
  - Requested URL: `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
  - Resolved URL: `https://data-nasa-bucket-production.s3.us-east-1.amazonaws.com/legacy/CMAPSSData.zip`
  - Note: The NASA PCoE Data Set Repository page (`https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/`) lists `https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`, which returned HTTP `403 Forbidden`; the official NASA Open Data Portal URL (`data.nasa.gov/docs/legacy/CMAPSSData.zip`) succeeded directly with HTTP `200 OK` without requiring any third-party mirror.
- **Downloaded Timestamp (UTC):** 2026-12-12T05:09Z
- **Archive File:** `CMAPSSData.zip`
  - Size: `12425978` bytes
  - SHA-256: `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`

### Extracted Files & SHA-256 Checksums

| Subset | File | Size (bytes) | Rows | Engines | SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| FD001 | `train_FD001.txt` | 3515356 | 20631 | 100 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| FD001 | `test_FD001.txt` | 2228855 | 13096 | 100 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| FD001 | `RUL_FD001.txt` | 429 | 100 | 100 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |
| FD002 | `train_FD002.txt` | 9082480 | 53759 | 260 | `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f` |
| FD002 | `test_FD002.txt` | 5734587 | 33991 | 259 | `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02` |
| FD002 | `RUL_FD002.txt` | 1110 | 259 | 259 | `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b` |
| FD003 | `train_FD003.txt` | 4213862 | 24720 | 100 | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| FD003 | `test_FD003.txt` | 2826651 | 16596 | 100 | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| FD003 | `RUL_FD003.txt` | 428 | 100 | 100 | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |
| FD004 | `train_FD004.txt` | 10350705 | 61249 | 249 | `27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218` |
| FD004 | `test_FD004.txt` | 6957759 | 41214 | 248 | `1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5` |
| FD004 | `RUL_FD004.txt` | 1084 | 248 | 248 | `196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1` |

> **FD004 Count Note:** NASA's bundled `readme.txt` transposes FD004's counts (`248` train / `249` test). Actual files in `CMAPSSData.zip` have **249** contiguous train engines (`1..249`, 61,249 rows) and **248** contiguous test engines (`1..248`, 41,214 rows, 248 RUL entries).

All raw files remain unmodified after extraction.

---

## Tier B: NASA N-CMAPSS (Safety & Availability Check — Not Downloaded)

- **Dataset:** Turbofan Engine Degradation Simulation Data Set-2 (N-CMAPSS; Arias Chao et al., *Data* 2021, 6(1), 5)
- **Disk Space Check (2026-12-12):** Free space on drive `C:\` is `122.16 GB` (`80%` threshold = `97.73 GB`; hard cap = `20.0 GB`). Literature/archive references report N-CMAPSS (`DS01..DS08` HDF5 files) at ~`12–15.7 GB` compressed (~`30+ GB` uncompressed).
- **Official URL Checks:**
  - `https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip` (listed on both `nasa.gov` PCoE repository and `data.phmsociety.org/nasa/`) returned **HTTP `403 Forbidden`** (no `Content-Length` accessible).
  - `https://data.nasa.gov/docs/legacy/N-CMAPSS.zip` returned **HTTP `404 Not Found`**.
- **Safety Decision:** Per Stage 1B safety rules, N-CMAPSS was **not downloaded** because no official NASA archive link returned `200 OK` with verifiable `Content-Length` and third-party Google Drive / Kaggle mirrors do not expose verifiable pre-download archive checksums/sizes. Tier A1/A2 proceeded cleanly; `src/data/ncmapss.py` implements the verified variable-group guardrails for future use if raw `.h5` files are provided locally.

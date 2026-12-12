# C-MAPSS Raw Dataset Provenance

- **Dataset:** Turbofan Engine Degradation Simulation Data Set (NASA C-MAPSS)
- **Download Source:** NASA Open Data Portal (official legacy archive)
  - Requested URL: `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
  - Resolved URL: `https://data-nasa-bucket-production.s3.us-east-1.amazonaws.com/legacy/CMAPSSData.zip`
  - Note: The NASA PCoE Data Set Repository page (`https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/`) lists `https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`, which returned HTTP `403 Forbidden`; the official NASA Open Data Portal URL (`data.nasa.gov/docs/legacy/CMAPSSData.zip`) succeeded directly with HTTP `200 OK` without requiring any third-party mirror.
- **Downloaded Timestamp (UTC):** 2026-12-12T05:09Z
- **Archive File:** `CMAPSSData.zip`
  - Size: `12425978` bytes
  - SHA-256: `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`

## Extracted Files & SHA-256 Checksums

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `train_FD001.txt` | 3515356 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| `test_FD001.txt` | 2228855 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| `RUL_FD001.txt` | 429 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |
| `train_FD002.txt` | 9082480 | `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f` |
| `test_FD002.txt` | 5734587 | `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02` |
| `RUL_FD002.txt` | 1110 | `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b` |

## Initial FD001 Integrity Check

- `train_FD001.txt`: 20,631 rows, 26 columns, 100 engines
- `test_FD001.txt`: 13,096 rows, 26 columns, 100 engines
- `RUL_FD001.txt`: 100 lines

All raw files remain unmodified after extraction.

# Pure-Julia Validation & Benchmark Report — 2026-11-29

Runtime: Julia `1.13.4` (`znver4`, `1` thread(s)). Zero Python or OpenCV dependencies.

## Oxford 48-Photograph Ground-Truth Accuracy (40 pairs)

| Mode | Features | Matches | Correct (≤3 px) | Pooled Precision | Accurate Homographies |
|---|---:|---:|---:|---:|---:|
| SIFT (`ratio=0.80`) | 249542 | 38552 | 34989 | 90.758% | 33 / 40 |
| RootSIFT (`ratio=0.80`) | 249542 | 39588 | 36706 | 92.720% | 34 / 40 |

### Per-Sequence Breakdown (SIFT / RootSIFT)

| Scene | Correct Matches (SIFT) | Homographies (SIFT) | Correct Matches (RootSIFT) | Homographies (RootSIFT) |
|---|---:|---:|---:|---:|
| bikes | 1845 / 2109 | 5 / 5 | 1908 / 2129 | 5 / 5 |
| trees | 3722 / 4585 | 3 / 5 | 4061 / 4862 | 4 / 5 |
| graf | 1434 / 2013 | 3 / 5 | 1582 / 2046 | 3 / 5 |
| wall | 10473 / 11006 | 3 / 5 | 10876 / 11360 | 3 / 5 |
| bark | 2440 / 2615 | 5 / 5 | 2475 / 2586 | 5 / 5 |
| boat | 4914 / 5508 | 4 / 5 | 5211 / 5584 | 4 / 5 |
| leuven | 3084 / 3326 | 5 / 5 | 3239 / 3420 | 5 / 5 |
| ubc | 7077 / 7390 | 5 / 5 | 7354 / 7601 | 5 / 5 |

## Oxford Timing Benchmark (`1` thread(s))

| Photograph | Size (w×h) | Features | Median (ms) | Min (ms) | Allocated (MiB) |
|---|---:|---:|---:|---:|---:|
| bikes_1 | 1000×700 | 3224 | 172.7 | 138.1 | 116.8 |
| trees_1 | 1000×700 | 12477 | 333.0 | 329.6 | 124.3 |
| graf_1 | 800×640 | 2729 | 109.9 | 108.6 | 85.7 |
| wall_1 | 1000×700 | 9175 | 264.1 | 263.1 | 122.4 |
| bark_1 | 765×512 | 3757 | 125.8 | 125.1 | 67.5 |
| boat_1 | 850×680 | 8356 | 214.1 | 211.3 | 102.1 |
| leuven_1 | 900×600 | 2310 | 100.8 | 100.2 | 90.0 |
| ubc_1 | 800×640 | 5037 | 147.5 | 145.9 | 87.8 |


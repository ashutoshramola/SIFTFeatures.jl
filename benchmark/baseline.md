# Local correctness-first benchmark

Julia 1.13.4; znver4; 1 Julia thread(s).
Five warmed samples per workload; image generation excluded. Allocation is the minimum recorded Julia allocation, not peak memory.

| Image | Features | Workload | Median ms | Minimum ms | Allocated MiB |
|---|---:|---|---:|---:|---:|
| 128×128 | 77 | Gaussian pyramid | 1.7 | 1.68 | 2.4 |
| 128×128 | 77 | Full SIFT | 3.42 | 3.41 | 2.89 |
| 128×128 | 77 | Self matching + mutual check | 0.07 | 0.07 | 0.01 |
| 256×256 | 98 | Gaussian pyramid | 8.05 | 8.0 | 9.59 |
| 256×256 | 98 | Full SIFT | 12.07 | 11.85 | 10.91 |
| 256×256 | 98 | Self matching + mutual check | 0.11 | 0.1 | 0.01 |
| 512×512 | 156 | Gaussian pyramid | 40.3 | 40.28 | 38.34 |
| 512×512 | 156 | Full SIFT | 52.06 | 51.82 | 42.96 |
| 512×512 | 156 | Self matching + mutual check | 0.24 | 0.24 | 0.02 |

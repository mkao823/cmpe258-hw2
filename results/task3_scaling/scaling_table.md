| model (layers × width) | non-embedding params | training FLOPs | val bpb (mean ± std) | change vs. smaller | paired p | per doubling of params | train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 × 128 | 0.39M | 0.039 PFLOP | 2.107 ± 0.003 | — | — | — | 0.8 min |
| 4 × 192 | 1.77M | 0.174 PFLOP | 1.897 ± 0.025 | -0.211 | 0.048 | -0.097 | 2.6 min |
| 4 × 256 | 3.15M | 0.309 PFLOP | 1.875 ± 0.013 | -0.022 | 0.242 | -0.026 | 3.7 min |
| 6 × 384 | 10.62M | 1.044 PFLOP | 1.803 ± 0.002 | -0.072 | 0.092 | -0.041 | 9.3 min |
| 8 × 512 | 25.17M | 2.474 PFLOP | 1.787 ± 0.008 | -0.016 | 0.257 | -0.013 | 18.7 min |

All runs: 16,384,000 training tokens, 2 seeds. Seed noise floor (median std): 0.0077 bpb.

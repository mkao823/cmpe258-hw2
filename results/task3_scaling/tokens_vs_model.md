| run | non-embedding params | tokens | training FLOPs | val bpb (mean ± std) | change vs. start | per seed | paired p | train time |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| start: 4 × 256 | 3.15M | 16.4M | 0.309 PFLOP | 1.875 ± 0.013 | — | — | — | 3.7 min |
| 2× tokens: 4 × 256 | 3.15M | 32.8M | 0.619 PFLOP | 1.751 ± 0.005 | -0.124 | [-0.119, -0.13] | 0.027 | 7.3 min |
| larger model: 6 × 384 | 10.62M | 16.4M | 1.044 PFLOP | 1.803 ± 0.002 | -0.072 | [-0.062, -0.083] | 0.092 | 9.3 min |

The 6 × 384 model has 3.38× the parameters of 4 × 256, so the gain per doubling of parameters is -0.041 bpb.
Doubling the tokens at 4 × 256 gives -0.124 bpb.

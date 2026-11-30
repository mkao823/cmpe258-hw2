| run | steps | passes | final val bpb (mean ± std) | per seed | final val loss (nats/token) | final train loss |
|---|---:|---:|---:|---|---:|---:|
| GPT-2 BPE, 2000 steps | 2000 | 54 | 2.996 ± 0.087 | [3.058, 2.935] | 6.422 | 1.336 |
| GPT-2 BPE, stopped at 400 steps | 400 | 11 | 2.146 ± 0.002 | [2.147, 2.144] | 4.599 | 3.979 |
| characters, 2000 steps (reference) | 2000 | 16 | 2.116 ± 0.001 | [2.115, 2.117] | 1.467 | 1.203 |

fix minus no fix: -0.851 bpb, per seed [-0.911, -0.79], paired p = 0.045
fixed GPT-2 BPE minus characters: +0.030 bpb, per seed [0.032, 0.028], paired p = 0.043

| configuration | val bpb (mean ± std) | change vs. row above | per seed | paired p |
|---|---:|---:|---|---:|
| GPT textbook (AdamW, cosine) | 2.505 ± 0.002 | — | — | — |
| + RMSNorm, RoPE | 2.143 ± 0.003 | -0.362 | [-0.3592, -0.3657] | 0.006 |
| + WSD schedule (AdamW) | 2.067 ± 0.000 | -0.076 | [-0.0773, -0.0738] | 0.015 |
| + Muon (WSD) | 1.826 ± 0.003 | -0.241 | [-0.2434, -0.2392] | 0.006 |
| control: Muon, cosine | 1.856 ± 0.008 | — | — | — |

Seed noise floor (median within-configuration std): 0.0026 bpb.

Whole chain, textbook -> + Muon: -0.679 bpb, per seed [-0.6799, -0.6788], paired p = 0.001.

2 x 2 of optimizer x schedule (RMSNorm + RoPE model, val bpb, mean of seeds):

| | cosine | WSD | WSD − cosine |
|---|---:|---:|---:|
| AdamW | 2.143 | 2.067 | -0.076 |
| Muon | 1.856 | 1.826 | -0.030 |
| Muon − AdamW | -0.287 | -0.241 | |

- schedule effect under AdamW: -0.076 bpb, per seed [-0.0773, -0.0738], paired p = 0.015
- schedule effect under Muon: -0.030 bpb, per seed [-0.0267, -0.0336], paired p = 0.073
- optimizer effect under cosine: -0.287 bpb, per seed [-0.2941, -0.2794], paired p = 0.016
- optimizer effect under WSD: -0.241 bpb, per seed [-0.2434, -0.2392], paired p = 0.006

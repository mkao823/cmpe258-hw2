"""HW2 report question 3: is a 2x larger model or 2x more tokens the better use of the same compute?

    python tokens_vs_model.py <scaling_sweep_dir> <tokens2x_sweep_dir> <out_dir>

Starting point: the 4 x 256 model at 16.4M tokens (d256_L4 in hw2_scaling).
  2x tokens  measured directly: the same model at 32.8M tokens (hw2_tokens2x), paired by seed.
  2x model   read off the scaling sweep: the gain from d256_L4 to the next size up (d384_L6),
             divided by log2 of the parameter ratio, i.e. the gain per doubling of parameters.
Both options cost about 2x the training FLOPs (FLOPs = 6 x non-embedding parameters x tokens).
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats


def load(sweep_dir):
    rows = []
    for mfile in sorted(Path(sweep_dir).glob("*/metrics.json")):
        m = json.loads(mfile.read_text())
        rows.append({"name": m["name"], "seed": m["seed"], "val_bpb": m["val_bpb"], "N": m["params_non_embedding"],
                     "tokens": m["tokens_seen"], "flops": 6 * m["params_non_embedding"] * m["tokens_seen"],
                     "train_min": m["train_time_sec"] / 60})
    return pd.DataFrame(rows)


def main(scaling_dir, tokens_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.concat([load(scaling_dir), load(tokens_dir)], ignore_index=True)
    runs[runs.name.isin(["d256_L4", "d256_L4_2x_tokens", "d384_L6"])].to_csv(out / "tokens_vs_model_runs.csv", index=False)
    by = lambda n: runs[runs.name == n].set_index("seed").sort_index()
    base, tok, big = by("d256_L4"), by("d256_L4_2x_tokens"), by("d384_L6")
    L = ["| run | non-embedding params | tokens | training FLOPs | val bpb (mean ± std) | change vs. start | per seed | paired p | train time |",
         "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for label, r in [("start: 4 × 256", base), ("2× tokens: 4 × 256", tok), ("larger model: 6 × 384", big)]:
        if r is base:
            d = per = p = "—"
        else:
            diff = r.val_bpb - base.val_bpb
            d, per = f"{diff.mean():+.3f}", str(list(diff.round(3)))
            p = f"{stats.ttest_rel(r.val_bpb, base.val_bpb).pvalue:.3f}"
        L.append(f"| {label} | {r.N.iloc[0] / 1e6:.2f}M | {r.tokens.iloc[0] / 1e6:.1f}M | {r.flops.iloc[0] / 1e15:.3f} PFLOP "
                 f"| {r.val_bpb.mean():.3f} ± {r.val_bpb.std():.3f} | {d} | {per} | {p} | {r.train_min.mean():.1f} min |")
    ratio = big.N.iloc[0] / base.N.iloc[0]
    per_doubling = (big.val_bpb.mean() - base.val_bpb.mean()) / math.log2(ratio)
    txt = "\n".join(L) + (f"\n\nThe 6 × 384 model has {ratio:.2f}× the parameters of 4 × 256, so the gain per doubling of "
                          f"parameters is {per_doubling:+.3f} bpb.\n"
                          f"Doubling the tokens at 4 × 256 gives {(tok.val_bpb - base.val_bpb).mean():+.3f} bpb.\n")
    (out / "tokens_vs_model.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])

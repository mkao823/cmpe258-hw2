"""HW2 Task 3: scaling at a fixed token budget -- bpb against model size and against training FLOPs.

    python scaling_plot.py <sweep_dir> <out_dir> [figure.png]

Reads the run directories of the hw2_scaling sweep.
  non-embedding parameters   from metrics.json (params_non_embedding)
  training FLOPs             6 x non-embedding parameters x training tokens   (tutorial section 1.6.7)
The table also gives, between neighbouring sizes, the paired t-test p-value (same seeds) and the
gain per doubling of parameters:
  (bpb_large - bpb_small) / log2(params_large / params_small)
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

SURFACE, INK, INK2, GRID, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def main(sweep_dir, out_dir, fig_path=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mfile in sorted(Path(sweep_dir).glob("*/metrics.json")):
        m = json.loads(mfile.read_text())
        rows.append({"name": m["name"], "seed": m["seed"], "val_bpb": m["val_bpb"], "params": m["params"],
                     "params_non_embedding": m["params_non_embedding"], "tokens_seen": m["tokens_seen"],
                     "steps": m["steps"], "flops": 6 * m["params_non_embedding"] * m["tokens_seen"],
                     "train_min": m["train_time_sec"] / 60, "peak_mem_gb": m["peak_mem_mb"] / 1024})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "scaling_runs.csv", index=False)
    s = (runs.groupby("name").agg(n=("val_bpb", "count"), bpb=("val_bpb", "mean"), std=("val_bpb", "std"),
                                  N=("params_non_embedding", "first"), flops=("flops", "first"),
                                  tokens=("tokens_seen", "first"), minutes=("train_min", "mean"))
         .sort_values("N").reset_index())
    L = ["| model (layers × width) | non-embedding params | training FLOPs | val bpb (mean ± std) | change vs. smaller | paired p | per doubling of params | train time |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, r in s.iterrows():
        if i == 0:
            d = per = pv = "—"
        else:
            p = s.iloc[i - 1]
            d = f"{r.bpb - p.bpb:+.3f}"
            per = f"{(r.bpb - p.bpb) / math.log2(r.N / p.N):+.3f}"
            a = runs[runs.name == p["name"]].set_index("seed").val_bpb.sort_index()
            b = runs[runs.name == r["name"]].set_index("seed").val_bpb.sort_index()
            pv = f"{stats.ttest_rel(b, a).pvalue:.3f}"
        w, l = r["name"].replace("d", "").split("_L")
        L.append(f"| {l} × {w} | {r.N / 1e6:.2f}M | {r.flops / 1e15:.3f} PFLOP | {r.bpb:.3f} ± {r['std']:.3f} | {d} | {pv} | {per} | {r.minutes:.1f} min |")
    txt = "\n".join(L) + (f"\n\nAll runs: {int(s.tokens.iloc[0]):,} training tokens, {runs.seed.nunique()} seeds. "
                          f"Seed noise floor (median std): {s['std'].median():.4f} bpb.\n")
    (out / "scaling_table.md").write_text(txt)
    print(txt)

    if fig_path:
        plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
                             "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), facecolor=SURFACE, sharey=True)
        for ax, col, xlabel in [(axes[0], "N", "non-embedding parameters"), (axes[1], "flops", "training FLOPs (6 × params × tokens)")]:
            ax.set_facecolor(SURFACE)
            ax.scatter(runs["params_non_embedding" if col == "N" else "flops"], runs.val_bpb, s=12, color=INK2, alpha=0.5, linewidths=0, zorder=4)
            ax.errorbar(s[col], s.bpb, yerr=s["std"], color=BLUE, marker="o", markersize=7, markeredgecolor=SURFACE,
                        markeredgewidth=1.5, linewidth=2, capsize=3, zorder=3)
            for _, r in s.iterrows():
                w, l = r["name"].replace("d", "").split("_L")
                ax.annotate(f"{l}×{w}\n{r.bpb:.3f}", (r[col], r.bpb + r["std"]), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8, color=INK2)
            ax.set_xscale("log")
            ax.set_xlabel(xlabel + " (log scale)")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=0, which="both")
            ax.margins(x=0.12, y=0.18)
        axes[0].set_ylabel("validation bits per byte (lower is better)")
        fig.suptitle(f"Validation bpb against model size at a fixed {s.tokens.iloc[0] / 1e6:.1f}M-token budget — FineWeb\n"
                     f"mean ± std over {runs.seed.nunique()} seeds, small dots = single runs; labels = layers × width",
                     fontsize=10, color=INK, x=0.01, y=0.98, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        print(f"wrote {fig_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])

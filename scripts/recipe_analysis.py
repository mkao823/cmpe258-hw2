"""HW2 Task 2: the training-recipe comparison -- table, paired differences, 2 x 2 control, curves.

    python recipe_analysis.py <sweep_dir> <out_dir> [figure.png]

Reads the run directories of the hw2_recipe sweep. Reports
  - final validation bpb per configuration (mean +/- std over seeds);
  - each step of the chain against the step before it: mean paired difference (same seeds) and the
    paired t-test p-value;
  - the 2 x 2 of optimizer (AdamW / Muon) x schedule (cosine / WSD), which separates the two parts
    of the plus_muon gain.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CHAIN = ["gpt_textbook", "plus_rmsnorm_rope", "plus_wsd", "plus_muon"]
LABEL = {"gpt_textbook": "GPT textbook (AdamW, cosine)", "plus_rmsnorm_rope": "+ RMSNorm, RoPE",
         "plus_wsd": "+ WSD schedule (AdamW)", "plus_muon": "+ Muon (WSD)", "muon_cosine": "control: Muon, cosine"}
COLOR = {"gpt_textbook": "#2a78d6", "plus_rmsnorm_rope": "#eb6834", "plus_wsd": "#1baf7a",
         "plus_muon": "#eda100", "muon_cosine": "#e87ba4"}


def load(sweep_dir: Path):
    runs, curves = [], []
    for mfile in sorted(sweep_dir.glob("*/metrics.json")):
        m = json.loads(mfile.read_text())
        runs.append({"name": m["name"], "seed": m["seed"], "val_bpb": m["val_bpb"], "params": m["params"],
                     "params_non_embedding": m["params_non_embedding"], "tokens_seen": m["tokens_seen"],
                     "train_min": m["train_time_sec"] / 60})
        ev = pd.read_json(mfile.parent / "eval_log.jsonl", lines=True)
        ev["name"], ev["seed"] = m["name"], m["seed"]
        curves.append(ev[["name", "seed", "step", "train_tokens", "bpb"]])
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


def paired(runs, a, b):
    """b minus a on matched seeds: (mean difference, per-seed differences, p-value)."""
    x = runs[runs.name == a].set_index("seed").val_bpb
    y = runs[runs.name == b].set_index("seed").val_bpb
    d = (y - x).dropna()
    p = stats.ttest_rel(y[d.index], x[d.index]).pvalue if len(d) > 1 else float("nan")
    return d.mean(), list(d.sort_index().round(4)), p


def main(sweep_dir, out_dir, fig_path=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, curves = load(Path(sweep_dir))
    runs.to_csv(out / "recipe_runs.csv", index=False)
    g = runs.groupby("name").val_bpb
    noise = g.std().median()
    L = ["| configuration | val bpb (mean ± std) | change vs. row above | per seed | paired p |", "|---|---:|---:|---|---:|"]
    for i, n in enumerate(CHAIN):
        if i == 0:
            L.append(f"| {LABEL[n]} | {g.mean()[n]:.3f} ± {g.std()[n]:.3f} | — | — | — |")
        else:
            d, per, p = paired(runs, CHAIN[i - 1], n)
            L.append(f"| {LABEL[n]} | {g.mean()[n]:.3f} ± {g.std()[n]:.3f} | {d:+.3f} | {per} | {p:.3f} |")
    if "muon_cosine" in g.mean():
        L.append(f"| {LABEL['muon_cosine']} | {g.mean()['muon_cosine']:.3f} ± {g.std()['muon_cosine']:.3f} | — | — | — |")
    txt = "\n".join(L) + f"\n\nSeed noise floor (median within-configuration std): {noise:.4f} bpb.\n"
    d, per, p = paired(runs, "gpt_textbook", "plus_muon")
    txt += f"\nWhole chain, textbook -> + Muon: {d:+.3f} bpb, per seed {per}, paired p = {p:.3f}.\n"

    if "muon_cosine" in g.mean():
        m = g.mean()
        txt += ("\n2 x 2 of optimizer x schedule (RMSNorm + RoPE model, val bpb, mean of seeds):\n\n"
                "| | cosine | WSD | WSD − cosine |\n|---|---:|---:|---:|\n"
                f"| AdamW | {m['plus_rmsnorm_rope']:.3f} | {m['plus_wsd']:.3f} | {m['plus_wsd'] - m['plus_rmsnorm_rope']:+.3f} |\n"
                f"| Muon | {m['muon_cosine']:.3f} | {m['plus_muon']:.3f} | {m['plus_muon'] - m['muon_cosine']:+.3f} |\n"
                f"| Muon − AdamW | {m['muon_cosine'] - m['plus_rmsnorm_rope']:+.3f} | {m['plus_muon'] - m['plus_wsd']:+.3f} | |\n\n")
        for a, b, what in [("plus_rmsnorm_rope", "plus_wsd", "schedule effect under AdamW"),
                           ("muon_cosine", "plus_muon", "schedule effect under Muon"),
                           ("plus_rmsnorm_rope", "muon_cosine", "optimizer effect under cosine"),
                           ("plus_wsd", "plus_muon", "optimizer effect under WSD")]:
            d, per, p = paired(runs, a, b)
            txt += f"- {what}: {d:+.3f} bpb, per seed {per}, paired p = {p:.3f}\n"
    (out / "recipe_table.md").write_text(txt)
    print(txt)

    if fig_path:
        plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
                             "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
        fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        agg = curves.groupby(["name", "train_tokens"]).bpb.agg(["mean", "std"]).reset_index()
        names = [n for n in CHAIN + ["muon_cosine"] if n in set(agg.name)]
        for n in names:
            c = agg[agg.name == n].sort_values("train_tokens")
            x = c.train_tokens / 1e6
            ax.fill_between(x, c["mean"] - c["std"].fillna(0), c["mean"] + c["std"].fillna(0), color=COLOR[n], alpha=0.15, linewidth=0)
            ax.plot(x, c["mean"], color=COLOR[n], linewidth=2, linestyle="--" if n == "muon_cosine" else "-",
                    label=f"{LABEL[n]}  ({g.mean()[n]:.3f})")
        final = agg[agg.train_tokens == agg.train_tokens.max()]["mean"]
        ax.set_ylim(final.min() - 0.05, final.max() + 0.75)
        ax.set_xlabel("training tokens (millions)")
        ax.set_ylabel("validation bits per byte (lower is better)")
        ax.set_title("Validation bpb during training, by recipe — FineWeb, 4 × 256 model\n"
                     f"mean of {runs.seed.nunique()} seeds, band = std; (final bpb) in legend; dashed = control",
                     fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="upper right", labelcolor=INK)
        Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        print(f"wrote {fig_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])

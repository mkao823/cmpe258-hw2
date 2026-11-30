"""HW2 Task 1, fix test: GPT-2 BPE trained for 2000 steps against the same run stopped at 400 steps.

    python tokenizer_fix.py <tokenizer_sweep_dir> <fix_sweep_dir> <data_dir> <out_dir> [figure.png]

Reads gpt2_bpe (and char, as the reference) from the hw2_tokenizers sweep and gpt2_bpe_400steps from
the hw2_tokenizer_fix sweep. Reports final validation bpb, passes over the data, the last training
loss, and the paired difference (same seeds) between the fixed and the unfixed run.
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
LABEL = {"gpt2_bpe": "GPT-2 BPE, 2000 steps", "gpt2_bpe_400steps": "GPT-2 BPE, stopped at 400 steps",
         "char": "characters, 2000 steps (reference)"}
COLOR = {"gpt2_bpe": "#e34948", "gpt2_bpe_400steps": "#2a78d6", "char": "#52514e"}


def load(sweep_dir: Path, data_dir: Path, names):
    runs, curves = [], []
    for mfile in sorted(sweep_dir.glob("*/metrics.json")):
        m = json.loads(mfile.read_text())
        if m["name"] not in names:
            continue
        meta = json.loads((data_dir / m["dataset"] / "meta.json").read_text())
        ev = pd.read_json(mfile.parent / "eval_log.jsonl", lines=True)
        tr = pd.read_json(mfile.parent / "train_log.jsonl", lines=True)
        runs.append({"name": m["name"], "seed": m["seed"], "steps": m["steps"],
                     "passes": m["tokens_seen"] / meta["n_train_tokens"], "final_bpb": m["val_bpb"],
                     "final_loss": m["val_loss"], "last_train_loss": tr.loss.tail(5).mean(),
                     "train_min": m["train_time_sec"] / 60})
        ev["name"], ev["seed"] = m["name"], m["seed"]
        curves.append(ev[["name", "seed", "step", "bpb"]])
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


def main(tok_dir, fix_dir, data_dir, out_dir, fig_path=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r1, c1 = load(Path(tok_dir), Path(data_dir), {"gpt2_bpe", "char"})
    r2, c2 = load(Path(fix_dir), Path(data_dir), {"gpt2_bpe_400steps"})
    runs, curves = pd.concat([r1, r2], ignore_index=True), pd.concat([c1, c2], ignore_index=True)
    runs.to_csv(out / "tokenizer_fix_runs.csv", index=False)
    L = ["| run | steps | passes | final val bpb (mean ± std) | per seed | final val loss (nats/token) | final train loss |",
         "|---|---:|---:|---:|---|---:|---:|"]
    for n in ["gpt2_bpe", "gpt2_bpe_400steps", "char"]:
        r = runs[runs.name == n].sort_values("seed")
        L.append(f"| {LABEL[n]} | {int(r.steps.iloc[0])} | {r.passes.mean():.0f} | {r.final_bpb.mean():.3f} ± {r.final_bpb.std():.3f} "
                 f"| {list(r.final_bpb.round(3))} | {r.final_loss.mean():.3f} | {r.last_train_loss.mean():.3f} |")
    txt = "\n".join(L) + "\n"
    for a, b, what in [("gpt2_bpe", "gpt2_bpe_400steps", "fix minus no fix"),
                       ("char", "gpt2_bpe_400steps", "fixed GPT-2 BPE minus characters")]:
        x = runs[runs.name == a].set_index("seed").final_bpb
        y = runs[runs.name == b].set_index("seed").final_bpb
        d = (y - x).sort_index()
        txt += f"\n{what}: {d.mean():+.3f} bpb, per seed {list(d.round(3))}, paired p = {stats.ttest_rel(y[d.index], x[d.index]).pvalue:.3f}"
    txt += "\n"
    (out / "tokenizer_fix_table.md").write_text(txt)
    print(txt)

    if fig_path:
        plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
                             "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
        fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        for n in ["gpt2_bpe", "gpt2_bpe_400steps"]:
            for seed, c in curves[curves.name == n].groupby("seed"):
                c = c.sort_values("step")
                ax.plot(c.step, c.bpb, color=COLOR[n], linewidth=1.8, marker="o", markersize=3,
                        label=LABEL[n] if seed == curves.seed.min() else None)
        ref = runs[runs.name == "char"].final_bpb.mean()
        ax.axhline(ref, color=COLOR["char"], linewidth=1.2, linestyle="--", label=f"characters, final ({ref:.3f})")
        ax.set_xlabel("training step (8192 tokens each)")
        ax.set_ylabel("validation bits per byte (lower is better)")
        ax.set_title("GPT-2 BPE on Tiny Shakespeare: full run against early stopping\none line per seed",
                     fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.06), labelcolor=INK)
        Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        print(f"wrote {fig_path}")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:6])

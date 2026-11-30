"""HW2 Task 1: per-tokenizer table (final and best validation bpb, passes over the data) and curves.

Reads every run directory of a nanolm sweep (metrics.json, eval_log.jsonl, train_log.jsonl) and the
dataset metadata that nanolm caches under data/nanolm/<dataset>/meta.json.

    python tokenizer_table.py <sweep_dir> <data_dir> <out_dir> [figure.png]

  passes      = training tokens seen / tokens in the training split (how often the corpus was read)
  final bpb   = validation bpb of the final model (metrics.json, whole validation split)
  best bpb    = lowest periodic validation bpb during training (eval_log.jsonl) and the step it occurred
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDER = ["char", "byte", "sp_bpe_512", "word_2048", "sp_bpe_2048", "sp_unigram_2048", "word_8192", "gpt2_bpe"]
LABEL = {"char": "characters", "byte": "bytes", "sp_bpe_512": "BPE 512", "word_2048": "word 2048",
         "sp_bpe_2048": "BPE 2048", "sp_unigram_2048": "unigram 2048", "word_8192": "word 8192",
         "gpt2_bpe": "GPT-2 BPE"}


def load(sweep_dir: Path, data_dir: Path):
    runs, curves = [], []
    for mfile in sorted(sweep_dir.glob("*/metrics.json")):
        d = mfile.parent
        m = json.loads(mfile.read_text())
        meta = json.loads((data_dir / m["dataset"] / "meta.json").read_text())
        ev = pd.read_json(d / "eval_log.jsonl", lines=True)
        tr = pd.read_json(d / "train_log.jsonl", lines=True)
        best = ev.loc[ev.bpb.idxmin()]
        runs.append({
            "name": m["name"], "seed": m["seed"], "vocab": meta["vocab_size"], "params": m["params"],
            "bytes_per_token": m["val_bytes_per_token"], "train_tokens": meta["n_train_tokens"],
            "passes": m["tokens_seen"] / meta["n_train_tokens"],
            "final_bpb": m["val_bpb"], "final_loss": m["val_loss"], "final_ppl": m["val_ppl"],
            "best_bpb": best.bpb, "best_step": int(best.step),
            "last_train_loss": tr.loss.tail(5).mean(), "train_min": m["train_time_sec"] / 60,
        })
        ev["name"], ev["seed"] = m["name"], m["seed"]
        curves.append(ev[["name", "seed", "step", "bpb"]])
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


def main(sweep_dir, data_dir, out_dir, fig_path=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, curves = load(Path(sweep_dir), Path(data_dir))
    runs.to_csv(out / "tokenizer_runs.csv", index=False)
    names = [n for n in ORDER if n in set(runs.name)] + sorted(set(runs.name) - set(ORDER))
    g = runs.groupby("name")
    lines = ["| tokenizer | vocab | params | bytes/token | passes | final val bpb | best val bpb | best at step | final val loss (nats/token) | final train loss |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pm = lambda s: f"{s.mean():.3f} ± {s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"
    for n in names:
        r = g.get_group(n)
        steps = ", ".join(str(s) for s in r.sort_values("seed").best_step)
        lines.append(f"| {LABEL.get(n, n)} | {r.vocab.iloc[0]:,} | {r.params.iloc[0] / 1e6:.2f}M | {r.bytes_per_token.mean():.2f} "
                     f"| {r.passes.mean():.0f} | {pm(r.final_bpb)} | {pm(r.best_bpb)} | {steps} "
                     f"| {r.final_loss.mean():.3f} | {r.last_train_loss.mean():.3f} |")
    table = "\n".join(lines)
    note = (f"\n\n{runs.seed.nunique()} seeds per tokenizer (mean ± std); best step listed per seed. "
            "Best bpb is the lowest periodic validation estimate (every 250 steps).\n")
    (out / "tokenizer_table.md").write_text(table + note)
    print(table + note)

    if fig_path:
        plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
                             "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
        fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        mean = curves.groupby(["name", "step"]).bpb.mean().reset_index()
        for i, n in enumerate(names):
            c = mean[mean.name == n].sort_values("step")
            ax.plot(c.step, c.bpb, color=COLORS[i % len(COLORS)], linewidth=2, marker="o", markersize=3.5,
                    label=LABEL.get(n, n))
        ax.set_ylim(2.0, mean.bpb.max() + 0.05)
        ax.set_xlabel("training step (8192 tokens each)")
        ax.set_ylabel("validation bits per byte (lower is better)")
        ax.set_title("Validation bpb during training, by tokenizer — Tiny Shakespeare\n"
                     f"same model and 16.4M-token budget; mean of {runs.seed.nunique()} seeds", fontsize=10,
                     color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), labelcolor=INK)
        Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        print(f"wrote {fig_path}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:5])

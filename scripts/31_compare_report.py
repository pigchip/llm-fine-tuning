#!/usr/bin/env python3
"""Aggregate per-model metrics + loss curves into a comparison report.

Reads:
  * eval/results/<tag>_metrics.json      (from 30_evaluate.py)
  * saves/<run>/trainer_log.jsonl        (LLaMA-Factory training log, optional)

Writes:
  * eval/results/loss_curves.png         (train loss vs. step, both models)
  * eval/results/report.md               (side-by-side table + winner call)

Usage:
    python scripts/31_compare_report.py \
        --model qwen3:saves/qwen3-8b-qdora \
        --model phi4:saves/phi4-qdora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULTS_DIR = Path("eval/results")


def _load_metrics(tag: str) -> dict | None:
    path = RESULTS_DIR / f"{tag}_metrics.json"
    if not path.exists():
        print(f"WARNING: missing {path} - run 30_evaluate.py for '{tag}'.")
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_loss_curve(run_dir: Path) -> tuple[list[int], list[float]]:
    """Parse LLaMA-Factory trainer_log.jsonl -> (steps, train_loss)."""
    log = run_dir / "trainer_log.jsonl"
    steps, losses = [], []
    if not log.exists():
        print(f"WARNING: no trainer_log.jsonl in {run_dir}; skipping curve.")
        return steps, losses
    with log.open(encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "loss" in rec and "current_steps" in rec:
                steps.append(rec["current_steps"])
                losses.append(rec["loss"])
    return steps, losses


def _plot_curves(curves: dict[str, tuple[list[int], list[float]]]) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not installed; skipping loss_curves.png")
        return None

    plt.figure(figsize=(8, 5))
    plotted = False
    for tag, (steps, losses) in curves.items():
        if steps and losses:
            plt.plot(steps, losses, label=tag)
            plotted = True
    if not plotted:
        plt.close()
        return None
    plt.xlabel("training step")
    plt.ylabel("train loss")
    plt.title("QDoRA training loss - Qwen3 vs Phi-4")
    plt.legend()
    plt.grid(True, alpha=0.3)
    out = RESULTS_DIR / "loss_curves.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    return out


def _pick_winner(metrics: list[dict]) -> str:
    valid = [m for m in metrics if m and m.get("eval_loss") is not None]
    if not valid:
        return "N/A (no metrics available)"
    best = min(valid, key=lambda m: m["eval_loss"])
    return f"**{best['tag']}** (lowest eval_loss = {best['eval_loss']})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", default=[],
                    metavar="tag:run_dir",
                    help="repeatable, e.g. qwen3:saves/qwen3-8b-qdora")
    args = ap.parse_args()

    if not args.model:
        args.model = ["qwen3:saves/qwen3-8b-qdora", "phi4:saves/phi4-qdora"]

    tags, run_dirs = [], {}
    for spec in args.model:
        tag, _, run = spec.partition(":")
        tags.append(tag)
        run_dirs[tag] = Path(run)

    metrics = [_load_metrics(t) for t in tags]
    curves = {t: _load_loss_curve(run_dirs[t]) for t in tags}
    curve_path = _plot_curves(curves)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Model Comparison Report - QDoRA Fine-Tune", ""]
    lines += ["## Quantitative metrics (held-out validation)", ""]
    lines += ["| Metric | " + " | ".join(tags) + " |",
              "|---|" + "---|" * len(tags)]

    def _row(label: str, key: str) -> str:
        cells = []
        for m in metrics:
            cells.append(str(m.get(key)) if m else " - ")
        return f"| {label} | " + " | ".join(cells) + " |"

    lines.append(_row("Val examples", "num_val_examples"))
    lines.append(_row("Eval loss (lower better)", "eval_loss"))
    lines.append(_row("Perplexity (lower better)", "perplexity"))
    lines.append(_row("Token accuracy (higher better)", "token_accuracy"))
    lines.append("")

    if curve_path:
        lines += ["## Training loss curves", "",
                  f"![loss curves]({curve_path.name})", ""]

    lines += ["## Qualitative review", "",
              "See `*_generations.jsonl` in this folder for side-by-side "
              "answers to the domain prompts in `eval/prompts.jsonl`. "
              "Have a domain expert score them for correctness, completeness, "
              "and tone.", ""]

    lines += ["## Recommendation", "",
              f"Selected model (by eval_loss): {_pick_winner(metrics)}", "",
              "Confirm the quantitative winner also wins the qualitative "
              "review before exporting to ONNX. Also weigh CPU inference cost: "
              "Phi-4 (~14B) is larger and slower on the Dev Box than Qwen3-8B.",
              ""]

    report = RESULTS_DIR / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report}")
    if curve_path:
        print(f"Wrote {curve_path}")


if __name__ == "__main__":
    main()

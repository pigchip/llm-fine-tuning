#!/usr/bin/env python3
"""Generate a PDF model-comparison report with SOTA agent-quality metrics.

This is the reusable command/function for the project. It aggregates every
available signal about the two fine-tuned models and renders a single polished
PDF that declares one clear overall winner (on QUALITY only):

  * intrinsic metrics   (eval loss, perplexity, token accuracy)  <- 30_evaluate
  * reference metrics   (ROUGE-1/2/L, BLEU, chrF, BERTScore)      <- report_utils
  * LLM-as-a-judge      (Copilot CLI win rate + avg score)        <- 32_judge
  * a weighted, normalized composite "Agent Quality Score"        <- report_utils
  * training loss curves, per-metric winners, qualitative samples,
    a deployment-context note (informational), and a methodology appendix.

The PDF step needs NO GPU and no trained model: it only reads the artifacts in
eval/results/. Anything missing (e.g. the judge file, or BERTScore) is omitted
and the composite weights renormalize, so it never crashes.

Function:
    generate_pdf_report(tags, run_dirs, results_dir=..., out_path=...) -> Path

CLI:
    python scripts/33_report_pdf.py                      # qwen3 vs phi4 defaults
    python scripts/33_report_pdf.py \
        --model qwen3:saves/qwen3-8b-qdora \
        --model phi4:saves/phi4-qdora \
        --out eval/results/comparison_report.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import report_utils as ru

RESULTS_DIR = Path("eval/results")

# Static model metadata (base model, size, license, chat template). Informational
# only: deployment cost is reported, NOT used to pick the winner.
MODEL_META: dict[str, dict] = {
    "qwen3": {"base": "Qwen/Qwen3-8B", "params": "8B",
              "license": "Apache-2.0", "template": "qwen"},
    "phi4":  {"base": "microsoft/phi-4", "params": "~14B",
              "license": "MIT", "template": "phi"},
}

# Rows shown in the raw-metrics table: (key, label, higher_is_better).
DISPLAY_METRICS = [
    ("eval_loss", "Eval loss", False),
    ("perplexity", "Perplexity", False),
    ("token_accuracy", "Token accuracy", True),
    ("rouge1", "ROUGE-1 F1", True),
    ("rouge2", "ROUGE-2 F1", True),
    ("rougeL", "ROUGE-L F1", True),
    ("bleu", "BLEU", True),
    ("chrf", "chrF", True),
    ("bertscore_f1", "BERTScore F1", True),
    ("judge_avg_score", "Judge avg (1-10)", True),
    ("judge_win_rate", "Judge win rate", True),
]

NAVY = (31, 59, 92)
GREEN = (34, 139, 34)
LIGHT = (238, 242, 248)
GREY = (110, 110, 110)


# ---------------------------------------------------------------------------
# text / number helpers (fpdf core fonts are latin-1)
# ---------------------------------------------------------------------------
def S(x) -> str:
    s = str(x)
    repl = {"\u2192": ">", "\u2014": "-", "\u2013": "-", "\u2022": "-",
            "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
            "\u25b2": "^", "\u2713": "*"}
    for a, b in repl.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def fmt(v, key: str = "") -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if key == "judge_win_rate":
            return f"{v * 100:.1f}%"
        if key in ("eval_loss", "perplexity", "judge_avg_score"):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return f"{v:.4f}"
    return str(v)


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
def _bar_chart(breakdown: list[dict], tags: list[str], out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not breakdown:
        return None
    labels = [b["label"] for b in breakdown]
    import numpy as np
    x = np.arange(len(labels))
    width = 0.8 / max(len(tags), 1)
    plt.figure(figsize=(9, 4.5))
    for i, t in enumerate(tags):
        vals = [b["norm"][t] for b in breakdown]
        plt.bar(x + i * width, vals, width, label=t)
    plt.xticks(x + width * (len(tags) - 1) / 2, labels, rotation=30, ha="right")
    plt.ylabel("normalized score (0-1)")
    plt.ylim(0, 1.05)
    plt.title("Normalized agent-quality metrics")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()
    return out


def _radar_chart(breakdown: list[dict], tags: list[str], out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None
    if len(breakdown) < 3:
        return None
    labels = [b["label"] for b in breakdown]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)
    for t in tags:
        vals = [b["norm"][t] for b in breakdown]
        vals += vals[:1]
        ax.plot(angles, vals, label=t)
        ax.fill(angles, vals, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Composite dimensions", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()
    return out


# ---------------------------------------------------------------------------
# PDF sections
# ---------------------------------------------------------------------------
def _h(pdf, text, size=14):
    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", size)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 8, S(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 10)


def _para(pdf, text, size=10):
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", size)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 5, S(text))
    pdf.ln(1)


def _winner_banner(pdf, comp, tags):
    winner = comp.get("winner")
    pdf.set_fill_color(*(GREEN if winner else GREY))
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    if winner:
        c = comp["composite"]
        others = ", ".join(
            f"{t} {c[t]:.3f}" for t in tags if t != winner)
        msg = (f"OVERALL WINNER: {winner.upper()}   "
               f"(composite {c[winner]:.3f} vs {others}; quality-only)")
    else:
        msg = "OVERALL WINNER: N/A (insufficient metrics)"
    pdf.multi_cell(0, 10, S(msg), fill=True, align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)


def _table(pdf, headers, rows, col_widths, winner_col_hi=None):
    """Simple manual table with header + zebra rows. winner_col_hi: index of a
    cell per row to render green/bold (list parallel to rows, or None)."""
    epw = pdf.epw
    widths = [epw * w for w in col_widths]
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(*NAVY)
    pdf.set_text_color(255, 255, 255)
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, S(h), border=0, align="C", fill=True)
    pdf.ln(7)
    pdf.set_text_color(0, 0, 0)
    for ri, row in enumerate(rows):
        fill = ri % 2 == 1
        pdf.set_fill_color(*LIGHT)
        hi = winner_col_hi[ri] if winner_col_hi else None
        for ci, (cell, w) in enumerate(zip(row, widths)):
            if ci == hi:
                pdf.set_font("Helvetica", "B", 9)
                pdf.set_text_color(*GREEN)
            else:
                pdf.set_font("Helvetica", "", 9)
                pdf.set_text_color(0, 0, 0)
            align = "L" if ci == 0 else "C"
            pdf.cell(w, 6, S(cell), border="B", align=align, fill=fill)
        pdf.ln(6)
    pdf.set_text_color(0, 0, 0)


# ---------------------------------------------------------------------------
# main report builder
# ---------------------------------------------------------------------------
def generate_pdf_report(
    tags: list[str],
    run_dirs: dict[str, Path],
    results_dir: Path = RESULTS_DIR,
    out_path: Path | None = None,
    with_bertscore: bool = True,
    sample_n: int = 3,
) -> Path:
    from fpdf import FPDF

    results_dir = Path(results_dir)
    out_path = Path(out_path or results_dir / "comparison_report.pdf")

    # ---- load artifacts + compute metrics ----
    per_model: dict[str, dict] = {}
    raw_metrics: dict[str, dict] = {}
    judge = ru.read_json(results_dir / "judge_results.json")
    for t in tags:
        mj = ru.read_json(results_dir / f"{t}_metrics.json") or {}
        scored = ru.read_jsonl(results_dir / f"{t}_scored.jsonl")
        rj = ru.compute_reference_metrics(scored, with_bertscore) if scored else {}
        judge_flat = {}
        if judge and t in judge.get("per_model", {}):
            pm = judge["per_model"][t]
            judge_flat = {
                "judge_win_rate": pm.get("win_rate"),
                "judge_avg_score": pm.get("avg_score"),
            }
        flat = ru.assemble_per_model_metrics(mj, rj, judge_flat)
        per_model[t] = flat
        raw_metrics[t] = flat

    comp = ru.compute_composite(per_model)

    # ---- charts ----
    bar = _bar_chart(comp["breakdown"], tags, results_dir / "_report_bars.png")
    radar = _radar_chart(comp["breakdown"], tags, results_dir / "_report_radar.png")
    loss_curve = results_dir / "loss_curves.png"

    # ---- render ----
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 12, S("QDoRA Model Comparison Report"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 6, S("Qwen3 vs Phi-4  -  agent-quality evaluation (quality-only "
                     "winner selection)"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    _winner_banner(pdf, comp, tags)

    # executive summary
    _h(pdf, "1. Executive summary")
    if comp.get("winner"):
        w = comp["winner"]
        _para(pdf,
              f"Across {len(comp['breakdown'])} scored quality dimensions "
              f"(weighted composite), {w.upper()} is the stronger model with a "
              f"composite Agent Quality Score of {comp['composite'][w]:.3f} "
              f"(margin {comp['margin']:.3f}). The composite combines an "
              f"LLM-as-a-judge win rate (Copilot CLI), semantic similarity "
              f"(BERTScore), lexical overlap (ROUGE / BLEU / chrF), and "
              f"intrinsic accuracy. Deployment cost is reported below for "
              f"context but does not affect winner selection.")
    else:
        _para(pdf, "Not enough metrics were available to declare a winner. Run "
                   "30_evaluate.py (and optionally 32_judge.py) for both models "
                   "first.")

    # model metadata
    _h(pdf, "2. Models under test")
    meta_rows = []
    for t in tags:
        m = MODEL_META.get(t, {})
        meta_rows.append([t, m.get("base", "-"), m.get("params", "-"),
                          m.get("license", "-"), m.get("template", "-")])
    _table(pdf, ["Tag", "Base model", "Params", "License", "Template"],
           meta_rows, [0.12, 0.40, 0.14, 0.20, 0.14])

    # raw metrics table with per-metric winners
    _h(pdf, "3. Metrics (per-model, with winners)")
    rows, hi = [], []
    for key, label, higher in DISPLAY_METRICS:
        vals = {t: raw_metrics[t].get(key) for t in tags}
        present = {t: v for t, v in vals.items() if isinstance(v, (int, float))}
        row = [label] + [fmt(vals[t], key) for t in tags]
        win_idx = None
        if len(present) == len(tags):
            best = (max if higher else min)(present, key=present.get)
            # winner cell index is 1 + position of tag in tags
            if len(set(present.values())) > 1:
                win_idx = 1 + tags.index(best)
        rows.append(row)
        hi.append(win_idx)
    _table(pdf, ["Metric"] + tags, rows,
           [0.40] + [0.60 / len(tags)] * len(tags), winner_col_hi=hi)
    pdf.ln(1)
    _para(pdf, "Green + bold marks the better value per row. Loss and perplexity "
               "are lower-is-better; all others higher-is-better. Dashes mean the "
               "metric was not available (e.g. BERTScore or judge not run).", 8)

    # composite breakdown
    _h(pdf, "4. Composite Agent Quality Score")
    if comp["breakdown"]:
        crows, chi = [], []
        for b in comp["breakdown"]:
            row = [b["label"], f"{b.get('weight_norm', b['weight']):.2f}"]
            for t in tags:
                row.append(f"{b['norm'][t]:.3f}")
            crows.append(row)
            best = max(tags, key=lambda t: b["norm"][t])
            chi.append(2 + tags.index(best)
                       if len(set(b["norm"].values())) > 1 else None)
        _table(pdf, ["Dimension", "Weight"] + [f"{t} (norm)" for t in tags],
               crows, [0.34, 0.16] + [0.50 / len(tags)] * len(tags),
               winner_col_hi=chi)
        # composite totals row
        pdf.ln(1)
        totals = "   ".join(f"{t}: {comp['composite'][t]:.3f}" for t in tags)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, S(f"Composite score  ->  {totals}"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        _para(pdf, "Each dimension is min-max normalized across the two models to "
                   "[0,1] (direction-aware), multiplied by its renormalized "
                   "weight, and summed. Weights: judge 0.40, BERTScore 0.20, "
                   "ROUGE-L 0.15, token-accuracy 0.10, BLEU 0.05, chrF 0.05, "
                   "perplexity 0.05; unavailable dimensions are dropped and the "
                   "rest renormalized.", 8)
    else:
        _para(pdf, "No comparable metrics available for a composite score.")

    # charts page
    pdf.add_page()
    _h(pdf, "5. Visual comparison")
    if bar and Path(bar).exists():
        pdf.image(str(bar), w=pdf.epw)
        pdf.set_x(pdf.l_margin)
        pdf.ln(2)
    if radar and Path(radar).exists():
        pdf.image(str(radar), w=pdf.epw * 0.72, x=pdf.epw * 0.14 + pdf.l_margin)
        pdf.set_x(pdf.l_margin)
        pdf.ln(2)
    if loss_curve.exists():
        _para(pdf, "Training loss (from trainer_log.jsonl):")
        pdf.image(str(loss_curve), w=pdf.epw)
        pdf.set_x(pdf.l_margin)
    if not (bar or radar or loss_curve.exists()):
        _para(pdf, "No charts available (matplotlib missing or no metrics).")

    # judge detail
    if judge:
        _h(pdf, "6. LLM-as-a-judge (Copilot CLI)")
        _para(pdf,
              f"Judge model: {judge.get('judge_model', 'auto')}. "
              f"Pairs evaluated: {judge.get('num_items', 0)} (each judged twice "
              f"with answers swapped to cancel position bias). Win rate credits "
              f"0.5 for ties.")
        jrows = []
        for t in tags:
            pm = judge["per_model"].get(t, {})
            jrows.append([t, fmt(pm.get("avg_score"), "judge_avg_score"),
                          fmt(pm.get("win_rate"), "judge_win_rate"),
                          str(pm.get("wins", "-")), str(pm.get("ties", "-")),
                          str(pm.get("losses", "-"))])
        _table(pdf, ["Tag", "Avg (1-10)", "Win rate", "W", "T", "L"], jrows,
               [0.20, 0.20, 0.20, 0.133, 0.133, 0.134])

    # qualitative samples
    _h(pdf, "7. Qualitative samples")
    samples = []
    if judge and judge.get("items"):
        for it in judge["items"][:sample_n]:
            samples.append((it["instruction"],
                            f"Judge winner: {it.get('winner')}. "
                            f"{it.get('rationale', '')}"))
    else:
        first_tag = tags[0]
        for r in ru.read_jsonl(results_dir / f"{first_tag}_scored.jsonl")[:sample_n]:
            samples.append((r.get("instruction", ""),
                            "gen: " + (r.get("generation", "")[:300])))
    if samples:
        for instr, note in samples:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 9)
            pdf.multi_cell(0, 5, S("Q: " + instr[:200]))
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*GREY)
            pdf.multi_cell(0, 5, S(note[:400]))
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
    else:
        _para(pdf, "No qualitative samples available.")

    # deployment context (informational)
    _h(pdf, "8. Deployment context (informational, not scored)")
    dep_rows = []
    for t in tags:
        m = MODEL_META.get(t, {})
        params = m.get("params", "-")
        note = ("larger -> slower + more RAM on the CPU Dev Box"
                if "14" in params else "smaller -> faster on CPU Dev Box")
        dep_rows.append([t, params, note])
    _table(pdf, ["Tag", "Params", "CPU Dev Box implication"], dep_rows,
           [0.16, 0.16, 0.68])
    _para(pdf, "The Dev Box is CPU-only (16 vCPU / 64 GB). After selecting the "
               "quality winner, export it to INT8 ONNX (scripts/40_export_onnx.sh). "
               "If two models are close on quality, the smaller one is cheaper to "
               "serve on CPU.", 9)

    # methodology appendix
    _h(pdf, "9. Methodology & frameworks")
    _para(pdf,
          "Reference-based metrics compare each model's generated answer to the "
          "held-out gold answer on a validation subset: ROUGE-1/2/L (rouge-score, "
          "lexical recall/precision), BLEU and chrF (sacrebleu, n-gram / character "
          "overlap), and BERTScore F1 (contextual-embedding semantic similarity). "
          "Intrinsic metrics (eval loss, perplexity, token accuracy) come from "
          "teacher-forced scoring. The LLM-as-a-judge follows the G-Eval / "
          "MT-Bench pairwise paradigm, implemented with the GitHub Copilot CLI in "
          "non-interactive mode; each pair is scored in both answer orders to "
          "mitigate position bias. The composite Agent Quality Score is a "
          "weighted, direction-aware, min-max-normalized blend of these signals; "
          "the winner is chosen on quality alone.")

    pdf.set_y(-15)
    pdf.set_font("Helvetica", "I", 7)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 5, S("Generated by scripts/33_report_pdf.py  -  QDoRA "
                     "Fine-Tune & Compare"), align="C")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))

    # machine-readable sidecar (winner + composite) for the frontend / tooling
    import json as _json
    from datetime import datetime as _dt

    summary = {
        "generated_at": _dt.now().isoformat(timespec="seconds"),
        "tags": tags,
        "winner": comp.get("winner"),
        "margin": comp.get("margin"),
        "composite": comp.get("composite"),
        "dimensions": [b["label"] for b in comp["breakdown"]],
        "pdf": str(out_path),
    }
    (out_path.parent / "comparison_summary.json").write_text(
        _json.dumps(summary, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", default=[],
                    metavar="tag:run_dir",
                    help="repeatable; e.g. qwen3:saves/qwen3-8b-qdora")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-bertscore", action="store_true",
                    help="skip BERTScore (faster; avoids the extra model load)")
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()

    if not args.model:
        args.model = ["qwen3:saves/qwen3-8b-qdora", "phi4:saves/phi4-qdora"]

    tags, run_dirs = [], {}
    for spec in args.model:
        tag, _, run = spec.partition(":")
        tags.append(tag)
        run_dirs[tag] = Path(run)

    out = generate_pdf_report(
        tags, run_dirs, results_dir=args.results_dir, out_path=args.out,
        with_bertscore=not args.no_bertscore, sample_n=args.samples)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

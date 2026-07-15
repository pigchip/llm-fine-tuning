#!/usr/bin/env python3
"""Reusable metric + scoring helpers for the model-comparison PDF report.

Pure, dependency-light functions (no model / GPU needed):
  * reference-based quality metrics on generated vs. gold answers
    (ROUGE-1/2/L, BLEU, chrF, and optional BERTScore),
  * min-max normalization across models,
  * a weighted composite "Agent Quality Score" and winner selection.

Heavy optional deps (rouge_score, sacrebleu, bert_score) are imported lazily so
this module can be imported anywhere; a missing metric is skipped gracefully and
the composite weights are renormalized over whatever is available.

Used by scripts/33_report_pdf.py. Nothing here needs CUDA.
"""
from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Composite "Agent Quality Score" specification.
# Each metric: display label, weight, and whether higher is better.
# Winner is decided on QUALITY ONLY (deployment cost is reported, not scored).
# Weights sum to 1.0; if a metric is unavailable for both models it is dropped
# and the remaining weights are renormalized.
# ---------------------------------------------------------------------------
METRIC_SPECS: list[dict] = [
    {"key": "judge_win_rate", "label": "Judge win rate",     "weight": 0.40, "higher": True},
    {"key": "bertscore_f1",   "label": "BERTScore F1",       "weight": 0.20, "higher": True},
    {"key": "rougeL",         "label": "ROUGE-L F1",         "weight": 0.15, "higher": True},
    {"key": "token_accuracy", "label": "Token accuracy",     "weight": 0.10, "higher": True},
    {"key": "bleu",           "label": "BLEU",               "weight": 0.05, "higher": True},
    {"key": "chrf",           "label": "chrF",               "weight": 0.05, "higher": True},
    {"key": "perplexity",     "label": "Perplexity",         "weight": 0.05, "higher": False},
]


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open(encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_json(path: Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8-sig"))


# ---------------------------------------------------------------------------
# Reference-based metrics (generated vs. gold answers)
# ---------------------------------------------------------------------------
def compute_reference_metrics(
    scored_rows: list[dict],
    with_bertscore: bool = True,
) -> dict:
    """Average ROUGE-1/2/L, BLEU, chrF (+ optional BERTScore) over rows.

    Each row must have 'reference' and 'generation' string fields. Returns a
    dict of metric_name -> float; unavailable metrics are simply omitted.
    """
    refs, hyps = [], []
    for r in scored_rows:
        ref = (r.get("reference") or "").strip()
        hyp = (r.get("generation") or "").strip()
        if ref and hyp:
            refs.append(ref)
            hyps.append(hyp)

    out: dict = {"num_scored": len(refs)}
    if not refs:
        return out

    # ROUGE ---------------------------------------------------------------
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        for ref, hyp in zip(refs, hyps):
            sc = scorer.score(ref, hyp)
            for k in agg:
                agg[k] += sc[k].fmeasure
        out["rouge1"] = round(agg["rouge1"] / len(refs), 6)
        out["rouge2"] = round(agg["rouge2"] / len(refs), 6)
        out["rougeL"] = round(agg["rougeL"] / len(refs), 6)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: ROUGE unavailable ({exc}); skipping.")

    # BLEU + chrF (corpus-level via sacrebleu) ----------------------------
    try:
        import sacrebleu

        out["bleu"] = round(
            sacrebleu.corpus_bleu(hyps, [refs]).score / 100.0, 6)
        out["chrf"] = round(
            sacrebleu.corpus_chrf(hyps, [refs]).score / 100.0, 6)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: sacrebleu unavailable ({exc}); skipping BLEU/chrF.")

    # BERTScore (optional, heavier) ---------------------------------------
    if with_bertscore:
        try:
            from bert_score import score as bertscore

            _, _, f1 = bertscore(hyps, refs, lang="en", rescale_with_baseline=False)
            out["bertscore_f1"] = round(float(f1.mean()), 6)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: BERTScore unavailable ({exc}); skipping.")

    return out


# ---------------------------------------------------------------------------
# Composite Agent Quality Score
# ---------------------------------------------------------------------------
def _normalize(values: dict[str, float], higher_is_better: bool) -> dict[str, float]:
    """Min-max normalize a {tag: value} map to [0,1] with direction.

    Equal values (or a single model) map to 0.5 so the metric stays neutral.
    """
    vs = list(values.values())
    lo, hi = min(vs), max(vs)
    if hi == lo:
        return {t: 0.5 for t in values}
    if higher_is_better:
        return {t: (v - lo) / (hi - lo) for t, v in values.items()}
    return {t: (hi - v) / (hi - lo) for t, v in values.items()}


def compute_composite(per_model: dict[str, dict]) -> dict:
    """Compute the weighted composite Agent Quality Score for each model.

    `per_model` maps tag -> flat dict of metric values (any subset of the keys
    in METRIC_SPECS). Returns a structured result with the per-metric raw
    values, normalized values, the (renormalized) weights actually used, each
    model's composite score, and the winner.
    """
    tags = list(per_model.keys())
    breakdown: list[dict] = []
    total_weight = 0.0
    composite = {t: 0.0 for t in tags}

    for spec in METRIC_SPECS:
        key = spec["key"]
        raw = {}
        for t in tags:
            v = per_model.get(t, {}).get(key)
            if isinstance(v, (int, float)):
                raw[t] = float(v)
        # include only if present (and numeric) for EVERY model
        if len(raw) != len(tags):
            continue
        norm = _normalize(raw, spec["higher"])
        breakdown.append({
            "key": key,
            "label": spec["label"],
            "weight": spec["weight"],
            "higher": spec["higher"],
            "raw": raw,
            "norm": norm,
        })
        total_weight += spec["weight"]
        for t in tags:
            composite[t] += spec["weight"] * norm[t]

    # renormalize by the weight actually applied so composite stays in [0,1]
    if total_weight > 0:
        composite = {t: round(v / total_weight, 6) for t, v in composite.items()}
        for b in breakdown:
            b["weight_norm"] = round(b["weight"] / total_weight, 6)

    winner = None
    margin = 0.0
    if composite:
        ordered = sorted(composite.items(), key=lambda kv: kv[1], reverse=True)
        winner = ordered[0][0]
        if len(ordered) > 1:
            margin = round(ordered[0][1] - ordered[1][1], 6)
        else:
            margin = round(ordered[0][1], 6)

    return {
        "tags": tags,
        "breakdown": breakdown,
        "total_weight_used": round(total_weight, 6),
        "composite": composite,
        "winner": winner,
        "margin": margin,
    }


def assemble_per_model_metrics(
    metrics_json: dict | None,
    ref_metrics: dict | None,
    judge_for_tag: dict | None,
) -> dict:
    """Flatten the three metric sources into one dict for compute_composite."""
    flat: dict = {}
    for src in (metrics_json, ref_metrics, judge_for_tag):
        if src:
            for k, v in src.items():
                if isinstance(v, (int, float)):
                    flat[k] = v
    return flat

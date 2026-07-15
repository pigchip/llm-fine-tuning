#!/usr/bin/env python3
"""LLM-as-a-judge using the GitHub Copilot CLI (SOTA pairwise evaluation).

Reads the per-model scored generations produced by 30_evaluate.py
(eval/results/<tag>_scored.jsonl) and, for each aligned prompt, asks the Copilot
CLI to judge the two answers head-to-head with a G-Eval / MT-Bench style rubric.
To reduce position bias each pair is judged twice with the answers swapped and
the two runs are averaged.

The Copilot CLI is driven in non-interactive "SDK" mode:
    copilot -p "<rubric prompt>" -s --no-color --allow-all-tools --no-ask-user
            [--model <judge-model>]
and the judge is instructed to return ONLY a compact JSON verdict.

Writes eval/results/judge_results.json:
  {
    "judge_model": "...",
    "num_items": N,
    "per_model": {
       "<tag>": {"avg_score": .., "wins": .., "ties": .., "losses": ..,
                 "win_rate": ..},
       ...
    },
    "items": [ {instruction, scores:{tag:..}, winner, rationale}, ... ]
  }

This step needs NO GPU; it only needs a working, authenticated `copilot` CLI.
If the CLI is not available the script warns and exits 0 without writing, so the
report generator simply omits the judge metric.

Usage:
    python scripts/32_judge.py \
        --model qwen3:eval/results/qwen3_scored.jsonl \
        --model phi4:eval/results/phi4_scored.jsonl \
        --judge-model gpt-5.6-sol --limit 30
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

RESULTS_DIR = Path("eval/results")
TIE_EPS = 0.5  # averaged-score gap below which an item is a tie


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _key(row: dict) -> str:
    return f"{row.get('instruction', '')}\u241f{row.get('input', '')}"


def _extract_json(text: str) -> dict | None:
    """Pull the last balanced {...} object out of arbitrary CLI output."""
    depth, start, last = 0, -1, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    last = text[start : i + 1]
    if last is None:
        return None
    try:
        return json.loads(last)
    except json.JSONDecodeError:
        # tolerate trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", last)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


def _build_prompt(instruction: str, inp: str, answer_a: str, answer_b: str) -> str:
    ctx = inp.strip() if inp and inp.strip() else "(none)"
    return (
        "You are an impartial expert evaluator (LLM-as-a-judge). Compare two AI "
        "assistant answers to the SAME user task and decide which is better.\n\n"
        f"# Task instruction\n{instruction}\n\n"
        f"# Additional input / context\n{ctx}\n\n"
        f"# Answer A\n{answer_a}\n\n"
        f"# Answer B\n{answer_b}\n\n"
        "# Criteria\nWeigh correctness/factual accuracy, completeness, relevance "
        "to the instruction, clarity, and helpfulness. Ignore answer length "
        "unless it harms quality. Do NOT favor an answer based on its position "
        "(A vs B). Do not use any tools.\n\n"
        "# Output\nRespond with ONLY a single JSON object, no prose and no code "
        "fences:\n"
        '{"winner": "A" | "B" | "tie", "score_a": <integer 1-10>, '
        '"score_b": <integer 1-10>, "rationale": "<one short sentence>"}'
    )


def _call_copilot(bin_spec: str, prompt: str, model: str, timeout: int) -> dict | None:
    cmd = shlex.split(bin_spec) + [
        "-p", prompt, "-s", "--no-color", "--allow-all-tools", "--no-ask-user",
    ]
    if model:
        cmd += ["--model", model]
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print("  WARNING: copilot call timed out; skipping this run.")
        return None
    except FileNotFoundError:
        return None
    if res.returncode != 0:
        print(f"  WARNING: copilot exited {res.returncode}: "
              f"{res.stderr.strip()[:200]}")
    return _extract_json(res.stdout)


def _score_pair(bin_spec, model, timeout, instr, inp, ans_a, ans_b):
    """Judge one pair twice (swapped) -> (avg_score_a, avg_score_b) or None."""
    v1 = _call_copilot(bin_spec, _build_prompt(instr, inp, ans_a, ans_b),
                       model, timeout)
    v2 = _call_copilot(bin_spec, _build_prompt(instr, inp, ans_b, ans_a),
                       model, timeout)
    a_scores, b_scores, rationale = [], [], ""
    if v1 and "score_a" in v1 and "score_b" in v1:
        a_scores.append(float(v1["score_a"]))
        b_scores.append(float(v1["score_b"]))
        rationale = str(v1.get("rationale", ""))
    if v2 and "score_a" in v2 and "score_b" in v2:
        # swapped run: score_a is B, score_b is A
        b_scores.append(float(v2["score_a"]))
        a_scores.append(float(v2["score_b"]))
        if not rationale:
            rationale = str(v2.get("rationale", ""))
    if not a_scores or not b_scores:
        return None
    return sum(a_scores) / len(a_scores), sum(b_scores) / len(b_scores), rationale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", default=[],
                    metavar="tag:scored.jsonl",
                    help="repeatable; e.g. qwen3:eval/results/qwen3_scored.jsonl")
    ap.add_argument("--judge-model", default="",
                    help="model id for the Copilot CLI judge (default: CLI auto)")
    ap.add_argument("--copilot-bin", default="copilot",
                    help="Copilot CLI command (shell-split; e.g. a full path)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap number of judged pairs (0 = all aligned pairs)")
    ap.add_argument("--timeout", type=int, default=180,
                    help="per-call timeout in seconds")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "judge_results.json")
    args = ap.parse_args()

    if not args.model:
        args.model = [
            "qwen3:eval/results/qwen3_scored.jsonl",
            "phi4:eval/results/phi4_scored.jsonl",
        ]
    if len(args.model) != 2:
        sys.exit("ERROR: exactly two --model tag:path specs are required.")

    tags, paths = [], {}
    for spec in args.model:
        tag, _, p = spec.partition(":")
        tags.append(tag)
        paths[tag] = Path(p)
    ta, tb = tags

    # availability probe
    probe = subprocess.run(
        shlex.split(args.copilot_bin) + ["--version"],
        capture_output=True, text=True)
    if probe.returncode != 0:
        print(f"WARNING: Copilot CLI '{args.copilot_bin}' not available; "
              "skipping judge step (report will omit judge metrics).")
        sys.exit(0)

    rows_a = {_key(r): r for r in _read_jsonl(paths[ta])}
    rows_b = {_key(r): r for r in _read_jsonl(paths[tb])}
    common = [k for k in rows_a if k in rows_b]
    if not common:
        print("WARNING: no aligned prompts between the two scored files; "
              "skipping judge step.")
        sys.exit(0)
    if args.limit:
        common = common[: args.limit]

    print(f"Judging {len(common)} pairs with Copilot CLI "
          f"(model={args.judge_model or 'auto'}) ...")

    items = []
    agg = {t: {"score_sum": 0.0, "wins": 0, "ties": 0, "losses": 0} for t in tags}
    decided = 0
    for i, k in enumerate(common, 1):
        ra, rb = rows_a[k], rows_b[k]
        res = _score_pair(
            args.copilot_bin, args.judge_model, args.timeout,
            ra["instruction"], ra.get("input", ""),
            ra.get("generation", ""), rb.get("generation", ""))
        if res is None:
            print(f"  [{i}/{len(common)}] no verdict; skipping.")
            continue
        sa, sb, rationale = res
        decided += 1
        agg[ta]["score_sum"] += sa
        agg[tb]["score_sum"] += sb
        if abs(sa - sb) < TIE_EPS:
            winner = "tie"
            agg[ta]["ties"] += 1
            agg[tb]["ties"] += 1
        elif sa > sb:
            winner = ta
            agg[ta]["wins"] += 1
            agg[tb]["losses"] += 1
        else:
            winner = tb
            agg[tb]["wins"] += 1
            agg[ta]["losses"] += 1
        items.append({
            "instruction": ra["instruction"],
            "scores": {ta: round(sa, 3), tb: round(sb, 3)},
            "winner": winner,
            "rationale": rationale,
        })
        print(f"  [{i}/{len(common)}] {ta}={sa:.1f} {tb}={sb:.1f} -> {winner}")

    if decided == 0:
        print("WARNING: judge produced no usable verdicts; not writing results.")
        sys.exit(0)

    per_model = {}
    for t in tags:
        a = agg[t]
        per_model[t] = {
            "avg_score": round(a["score_sum"] / decided, 4),
            "wins": a["wins"],
            "ties": a["ties"],
            "losses": a["losses"],
            # adjusted win rate in [0,1]: wins + half-credit for ties
            "win_rate": round((a["wins"] + 0.5 * a["ties"]) / decided, 4),
        }

    out = {
        "judge_model": args.judge_model or "auto",
        "num_items": decided,
        "per_model": per_model,
        "items": items,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    for t in tags:
        pm = per_model[t]
        print(f"  {t}: avg={pm['avg_score']} win_rate={pm['win_rate']} "
              f"(W{pm['wins']}/T{pm['ties']}/L{pm['losses']})")


if __name__ == "__main__":
    main()

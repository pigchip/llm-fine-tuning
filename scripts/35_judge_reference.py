#!/usr/bin/env python3
"""Reference-graded LLM-as-a-judge using the GitHub Copilot CLI.

Unlike ``32_judge.py`` (which compares two models head-to-head), this script
judges a SINGLE model's answers against the **gold reference** answer for each
question. It is meant to measure how well a model reproduces the knowledge it
was trained on: point it at a scored file whose questions come from the
ingestion knowledge set (the ``alpaca.jsonl`` the model was fine-tuned on) and
the Copilot CLI grades each generated answer for correctness/faithfulness vs the
gold answer.

Input: ``eval/results/<tag>_scored.jsonl`` rows with fields
``instruction`` / ``input`` / ``reference`` (gold) / ``generation`` (model).
These are produced by ``30_evaluate.py`` (merged) or ``34_eval_onnx.py`` (ONNX);
pass ``--val data/ingest/<source>/<slug>/alpaca.jsonl`` there to evaluate on the
ingestion knowledge questions.

For each item the judge returns a JSON verdict:
    {"score": <1-10>, "verdict": "correct"|"partial"|"incorrect",
     "rationale": "<one short sentence>"}

Writes ``eval/results/<tag>_reference_judge.json``:
    {"tag": ..., "judge_model": ..., "num_items": N,
     "avg_score": .., "accuracy": <fraction correct>,
     "verdicts": {"correct": .., "partial": .., "incorrect": ..},
     "items": [ {instruction, score, verdict, rationale}, ... ]}

Needs an authenticated ``copilot`` on PATH; no GPU. If the CLI is unavailable it
warns and exits 0 without writing.

Usage:
    python scripts/35_judge_reference.py --tag qwen3-onnx --limit 20
    python scripts/35_judge_reference.py \
        --scored eval/results/qwen3-onnx_scored.jsonl --judge-model gpt-5.6-sol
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
        cleaned = re.sub(r",\s*([}\]])", r"\1", last)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


def _build_prompt(instruction: str, inp: str, reference: str, answer: str) -> str:
    ctx = inp.strip() if inp and inp.strip() else "(none)"
    return (
        "You are an impartial expert grader (LLM-as-a-judge). Grade a single AI "
        "assistant answer against the KNOWN CORRECT (gold) answer for a "
        "knowledge question. The gold answer is the ground truth extracted from "
        "the source material the model should have learned.\n\n"
        f"# Question\n{instruction}\n\n"
        f"# Additional input / context\n{ctx}\n\n"
        f"# Gold (correct) answer\n{reference}\n\n"
        f"# Model answer to grade\n{answer}\n\n"
        "# Criteria\nJudge whether the model answer is factually consistent "
        "with the gold answer and covers its key points. Reward correctness and "
        "completeness relative to the gold answer; penalize contradictions, "
        "hallucinations, and missing key facts. Ignore style, verbosity, and any "
        "chain-of-thought; grade only the substance. Do not use any tools.\n\n"
        "# Output\nRespond with ONLY a single JSON object, no prose and no code "
        "fences:\n"
        '{"score": <integer 1-10>, "verdict": "correct" | "partial" | '
        '"incorrect", "rationale": "<one short sentence>"}'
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
        print("  WARNING: copilot call timed out; skipping this item.")
        return None
    except FileNotFoundError:
        return None
    if res.returncode != 0:
        print(f"  WARNING: copilot exited {res.returncode}: "
              f"{res.stderr.strip()[:200]}")
    return _extract_json(res.stdout)


def _norm_verdict(v: str, score: float) -> str:
    v = (v or "").strip().lower()
    if v in ("correct", "partial", "incorrect"):
        return v
    # Fall back to score thresholds if the verdict label is missing/unknown.
    if score >= 8:
        return "correct"
    if score >= 5:
        return "partial"
    return "incorrect"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tag", help="resolves eval/results/<tag>_scored.jsonl")
    src.add_argument("--scored", type=Path,
                     help="explicit path to a *_scored.jsonl file")
    ap.add_argument("--judge-model", default="",
                    help="model id for the Copilot CLI judge (default: CLI auto)")
    ap.add_argument("--copilot-bin", default="copilot",
                    help="Copilot CLI command (shell-split; e.g. a full path)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap number of judged items (0 = all)")
    ap.add_argument("--timeout", type=int, default=180,
                    help="per-call timeout in seconds")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.scored:
        scored_path = args.scored
        tag = scored_path.name.replace("_scored.jsonl", "")
    else:
        tag = args.tag
        scored_path = RESULTS_DIR / f"{tag}_scored.jsonl"
    out_path = args.out or (RESULTS_DIR / f"{tag}_reference_judge.json")

    rows = _read_jsonl(scored_path)
    if not rows:
        sys.exit(f"ERROR: no rows in {scored_path}. Run evaluation first.")

    # availability probe
    probe = subprocess.run(
        shlex.split(args.copilot_bin) + ["--version"],
        capture_output=True, text=True)
    if probe.returncode != 0:
        print(f"WARNING: Copilot CLI '{args.copilot_bin}' not available; "
              "skipping reference judge step.")
        sys.exit(0)

    if args.limit:
        rows = rows[: args.limit]

    items: list[dict] = []
    scores: list[float] = []
    verdicts = {"correct": 0, "partial": 0, "incorrect": 0}
    for i, r in enumerate(rows, 1):
        instr = r.get("instruction", "")
        inp = r.get("input", "")
        ref = r.get("reference", "")
        gen = r.get("generation", "")
        print(f"[{tag}] judging {i}/{len(rows)}")
        v = _call_copilot(
            args.copilot_bin,
            _build_prompt(instr, inp, ref, gen),
            args.judge_model, args.timeout)
        if not v or "score" not in v:
            print("  skipped (no verdict).")
            continue
        try:
            score = float(v["score"])
        except (TypeError, ValueError):
            continue
        verdict = _norm_verdict(str(v.get("verdict", "")), score)
        verdicts[verdict] += 1
        scores.append(score)
        items.append({
            "instruction": instr,
            "score": score,
            "verdict": verdict,
            "rationale": str(v.get("rationale", "")),
        })

    n = len(scores)
    if n == 0:
        sys.exit("ERROR: judge returned no usable verdicts.")

    result = {
        "tag": tag,
        "scored_file": str(scored_path),
        "judge_model": args.judge_model or "(CLI default)",
        "num_items": n,
        "avg_score": round(sum(scores) / n, 3),
        "accuracy": round(verdicts["correct"] / n, 3),
        "verdicts": verdicts,
        "items": items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[{tag}] reference judge -> {out_path}: "
          f"avg_score={result['avg_score']} accuracy={result['accuracy']} "
          f"verdicts={verdicts}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate an exported ONNX (INT4/INT8) model on the held-out validation set.

This is the CPU / ONNX counterpart of ``30_evaluate.py``. It runs the quantized
model through the ``onnxruntime-genai`` runtime (via ``sdk.inference.OnnxLLM``)
and produces the SAME artifacts that the AI judge (``32_judge.py``) and the
compare report (``31_compare_report.py``) already consume:

  * eval/results/<tag>_scored.jsonl       (instruction / input / reference /
                                           generation) -> ROUGE/BLEU/chrF/
                                           BERTScore + AI judge
  * eval/results/<tag>_generations.jsonl  (qualitative prompts)
  * eval/results/<tag>_metrics.json       (reference metrics + backend note)

Unlike the merged-model path, teacher-forced metrics (eval_loss, perplexity,
token_accuracy) are NOT computed here: the genai runtime does not expose
per-token logits in a practical way. Those fields are written as ``null`` and
the model quality is measured with reference-based metrics + the AI judge.

Typical use: evaluate the deployed ONNX under its own tag (e.g. ``qwen3-onnx``)
and then judge it head-to-head against the merged model (``qwen3``) to quantify
the quality lost to quantization.

Usage:
    python scripts/34_eval_onnx.py \
        --onnx onnx/qwen3-8b-qdora-files-readme-merge \
        --tag qwen3-onnx --gen-limit 20

Runs on CPU only. Needs onnxruntime-genai + transformers (see sdk/inference.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# scripts/ is on sys.path[0]; add the repo root so we can import the SDK.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import report_utils as ru  # noqa: E402  (scripts/ dir import)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _prompt_text(ex: dict) -> str:
    instr = ex.get("instruction", "")
    inp = ex.get("input", "")
    return instr if not inp else f"{instr}\n\n{inp}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", required=True,
                    help="path to the exported ONNX model dir (contains "
                         "model.onnx + genai_config.json + tokenizer)")
    ap.add_argument("--tag", required=True,
                    help="short label for outputs, e.g. qwen3-onnx")
    ap.add_argument("--val", type=Path, default=Path("data/processed/val.jsonl"))
    ap.add_argument("--prompts", type=Path, default=Path("eval/prompts.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--think", dest="think", action="store_true", default=False,
                    help="keep the model's <think> reasoning block (Qwen3). "
                         "Off by default so the model answers directly and the "
                         "answer (not the reasoning) is what gets graded.")
    ap.add_argument("--gen-limit", type=int, default=20,
                    help="how many val examples to generate answers for "
                         "(written to <tag>_scored.jsonl). 0 = skip.")
    ap.add_argument("--system-prompt", default="",
                    help="optional system message for every turn")
    ap.add_argument("--no-bertscore", action="store_true",
                    help="skip BERTScore (heavier) when computing metrics")
    args = ap.parse_args()

    onnx_dir = Path(args.onnx)
    if not onnx_dir.is_dir():
        raise SystemExit(f"ERROR: ONNX model dir not found: {onnx_dir}")

    # Import the SDK lazily so the argument errors above are fast/clear.
    from sdk.inference import GenerationConfig, OnnxLLM

    print(f"[{args.tag}] loading ONNX model {onnx_dir} on CPU (onnxruntime-genai)")
    llm = OnnxLLM(str(onnx_dir),
                  system_prompt=args.system_prompt or None)
    gen_cfg = GenerationConfig(max_new_tokens=args.max_new_tokens,
                               do_sample=False,
                               enable_thinking=args.think)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- scored generations on the val set (reference + generation) ----
    scored_rows: list[dict] = []
    if args.gen_limit:
        val = _read_jsonl(args.val)
        subset = val[: args.gen_limit] if args.gen_limit else val
        scored_path = args.out_dir / f"{args.tag}_scored.jsonl"
        with scored_path.open("w", encoding="utf-8") as fh:
            for i, ex in enumerate(subset, 1):
                gen = llm.generate(_prompt_text(ex), gen_cfg)
                row = {
                    "instruction": ex.get("instruction", ""),
                    "input": ex.get("input", ""),
                    "reference": ex.get("output", ""),
                    "generation": gen.strip(),
                }
                scored_rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{args.tag}] scored {i}/{len(subset)}")
        print(f"[{args.tag}] scored generations ({len(subset)}) -> {scored_path}")

    # ---- reference-based metrics over the scored generations ----
    ref_metrics = (ru.compute_reference_metrics(
        scored_rows, with_bertscore=not args.no_bertscore)
        if scored_rows else {"num_scored": 0})

    metrics = {
        "tag": args.tag,
        "model": str(onnx_dir),
        "backend": "onnx",
        "quantization": "INT4 weights + INT8 compute",
        # Teacher-forced metrics are not available via the genai runtime.
        "eval_loss": None,
        "perplexity": None,
        "token_accuracy": None,
        **ref_metrics,
    }
    metrics_path = args.out_dir / f"{args.tag}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[{args.tag}] metrics -> {metrics_path}: {metrics}")

    # ---- qualitative generations ----
    prompts = _read_jsonl(args.prompts)
    if prompts:
        gen_path = args.out_dir / f"{args.tag}_generations.jsonl"
        with gen_path.open("w", encoding="utf-8") as fh:
            for ex in prompts:
                text = llm.generate(_prompt_text(ex), gen_cfg)
                fh.write(json.dumps({
                    "instruction": ex.get("instruction", ""),
                    "input": ex.get("input", ""),
                    "generation": text.strip(),
                }, ensure_ascii=False) + "\n")
        print(f"[{args.tag}] generations -> {gen_path}")


if __name__ == "__main__":
    main()

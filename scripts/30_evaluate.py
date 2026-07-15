#!/usr/bin/env python3
"""Evaluate a merged model on the held-out validation set.

Computes quantitative metrics on `data/processed/val.jsonl`:
  * eval_loss and perplexity (teacher-forced, over the response tokens)
  * token-level accuracy (next-token argmax vs. gold, over response tokens)
And generates free-form answers for the qualitative prompts in
`eval/prompts.jsonl` for side-by-side human review.

Results are written to eval/results/<tag>_metrics.json and
eval/results/<tag>_generations.jsonl.

Usage:
    python scripts/30_evaluate.py \
        --model merged/qwen3-8b --template qwen --tag qwen3
    python scripts/30_evaluate.py \
        --model merged/phi4     --template phi  --tag phi4

Run on the training box (GPU) after merging. Requires transformers + torch.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_prompt(tokenizer, instruction: str, inp: str) -> str:
    user = instruction if not inp else f"{instruction}\n\n{inp}"
    messages = [{"role": "user", "content": user}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _score_example(model, tokenizer, prompt: str, target: str, device):
    """Teacher-forced loss + token accuracy over the target tokens only."""
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    target_ids = tokenizer(target, return_tensors="pt",
                           add_special_tokens=False).input_ids.to(device)
    input_ids = torch.cat([prompt_ids, target_ids], dim=1)

    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100  # ignore the prompt portion

    out = model(input_ids=input_ids, labels=labels)
    loss = out.loss.item()

    # token accuracy over target positions
    logits = out.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    preds = logits.argmax(dim=-1)
    mask = shift_labels != -100
    correct = ((preds == shift_labels) & mask).sum().item()
    total = mask.sum().item()
    return loss, correct, total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="path to merged model dir")
    ap.add_argument("--template", default="", help="(informational) chat template name")
    ap.add_argument("--tag", required=True, help="short label, e.g. qwen3 / phi4")
    ap.add_argument("--val", type=Path, default=Path("data/processed/val.jsonl"))
    ap.add_argument("--prompts", type=Path, default=Path("eval/prompts.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap val examples for a quick run (0 = all)")
    ap.add_argument("--gen-limit", type=int, default=50,
                    help="how many val examples to generate answers for "
                         "(written to <tag>_scored.jsonl for ROUGE/BLEU/"
                         "BERTScore/judge). 0 = skip.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{args.tag}] loading {args.model} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    # ---- quantitative metrics ----
    val = _read_jsonl(args.val)
    if args.limit:
        val = val[: args.limit]

    sum_loss, n, sum_correct, sum_tokens = 0.0, 0, 0, 0
    for ex in val:
        prompt = _build_prompt(tokenizer, ex["instruction"], ex.get("input", ""))
        loss, correct, total = _score_example(
            model, tokenizer, prompt, ex["output"], device)
        if total == 0:
            continue
        sum_loss += loss
        sum_correct += correct
        sum_tokens += total
        n += 1

    eval_loss = sum_loss / max(n, 1)
    metrics = {
        "tag": args.tag,
        "model": args.model,
        "num_val_examples": n,
        "eval_loss": round(eval_loss, 6),
        "perplexity": round(math.exp(eval_loss), 4) if eval_loss < 20 else None,
        "token_accuracy": round(sum_correct / max(sum_tokens, 1), 6),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / f"{args.tag}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[{args.tag}] metrics -> {metrics_path}: {metrics}")

    # ---- scored generations on the val set (reference + generation) ----
    # Used by report_utils for ROUGE/BLEU/chrF/BERTScore and by 32_judge.py.
    if args.gen_limit:
        scored_path = args.out_dir / f"{args.tag}_scored.jsonl"
        subset = val[: args.gen_limit]
        with scored_path.open("w", encoding="utf-8") as fh:
            for ex in subset:
                prompt = _build_prompt(
                    tokenizer, ex["instruction"], ex.get("input", ""))
                ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
                out = model.generate(
                    ids, max_new_tokens=args.max_new_tokens, do_sample=False)
                gen = tokenizer.decode(
                    out[0, ids.shape[1]:], skip_special_tokens=True)
                fh.write(json.dumps({
                    "instruction": ex["instruction"],
                    "input": ex.get("input", ""),
                    "reference": ex["output"],
                    "generation": gen.strip(),
                }, ensure_ascii=False) + "\n")
        print(f"[{args.tag}] scored generations ({len(subset)}) -> {scored_path}")

    # ---- qualitative generations ----
    gen_path = args.out_dir / f"{args.tag}_generations.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for ex in _read_jsonl(args.prompts):
            prompt = _build_prompt(tokenizer, ex["instruction"], ex.get("input", ""))
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            out = model.generate(
                ids, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = tokenizer.decode(
                out[0, ids.shape[1]:], skip_special_tokens=True)
            fh.write(json.dumps({
                "instruction": ex["instruction"],
                "input": ex.get("input", ""),
                "generation": text.strip(),
            }, ensure_ascii=False) + "\n")
    print(f"[{args.tag}] generations -> {gen_path}")


if __name__ == "__main__":
    main()

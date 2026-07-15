"""Example usage of the OnnxLLM inference SDK on the CPU-only Dev Box.

Run:
    python sdk/example_usage.py --model onnx/qwen3-8b
"""
from __future__ import annotations

import argparse
import time

from inference import GenerationConfig, OnnxLLM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="onnx/qwen3-8b",
                    help="path to the exported quantized ONNX model directory")
    ap.add_argument("--threads", type=int, default=None,
                    help="ONNX Runtime intra-op threads (default: min(cpu,16))")
    args = ap.parse_args()

    print(f"Loading model from {args.model} ...")
    llm = OnnxLLM(
        args.model,
        num_threads=args.threads,
        system_prompt="You are a concise, accurate IT operations assistant.",
    )

    prompts = [
        "Explain what a load balancer does in one paragraph.",
        "Write a bash command to show disk usage of the current directory, sorted.",
        "What is the difference between authentication and authorization?",
    ]

    cfg = GenerationConfig(max_new_tokens=200, do_sample=False)
    for prompt in prompts:
        print("\n" + "=" * 70)
        print("PROMPT:", prompt)
        t0 = time.time()
        answer = llm.generate(prompt, cfg)
        dt = time.time() - t0
        print(f"ANSWER ({dt:.1f}s):\n{answer}")


if __name__ == "__main__":
    main()

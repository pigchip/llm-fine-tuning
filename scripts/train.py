#!/usr/bin/env python3
"""Training launcher that wraps LLaMA-Factory with a QDoRA compatibility shim.

Why this exists
---------------
LLaMA-Factory (through 0.9.5 / main) guards DoRA with:

    if use_dora and model.quantization_method not in (None, QuantizationMethod.BNB):
        raise ValueError("DoRA is not compatible with PTQ-quantized models.")

But `QuantizationMethod.BNB` is defined as the string ``"bnb"``, while
`transformers` sets ``model.quantization_method`` to ``"bitsandbytes"`` for
on-the-fly bitsandbytes 4-bit models. The two never compare equal, so **valid
bnb-based QDoRA (4-bit + DoRA) is wrongly rejected**. This is an upstream
regression, not a problem with our configs.

This launcher patches the single comparison value to ``"bitsandbytes"`` so that
legitimate bnb QDoRA is allowed, while genuine PTQ methods (gptq/awq/…) are
still correctly rejected. Nothing is written to site-packages, so the fix
survives dependency reinstalls.

Usage (drop-in replacement for `llamafactory-cli train <config>`):
    python scripts/train.py configs/qwen3_qdora.yaml
"""
from __future__ import annotations

from llamafactory.model import adapter as _adapter


def _apply_qdora_bnb_shim() -> None:
    # QuantizationMethod is referenced exactly once in adapter.py - the DoRA
    # guard - so replacing the compared value here is safe and surgical.
    class _CompatQuantizationMethod:
        BNB = "bitsandbytes"  # match what transformers actually sets

    _adapter.QuantizationMethod = _CompatQuantizationMethod


def main() -> None:
    _apply_qdora_bnb_shim()
    # Imported after the shim so the patched module is in effect.
    from llamafactory.train.tuner import run_exp

    run_exp()


if __name__ == "__main__":
    main()

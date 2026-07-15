"""CPU-only inference SDK for the exported quantized ONNX model.

Designed to run on the Microsoft Dev Box (16 vCPU, 64 GB RAM, no GPU).
Wraps the onnxruntime-genai runtime so callers don't touch its details.

The model is produced by ``scripts/40_export_onnx.sh`` with the
onnxruntime-genai model builder (INT4 weights + INT8 compute for CPU). The
folder contains ``model.onnx`` (+ ``model.onnx.data``), ``genai_config.json``
and the tokenizer files.

Example:
    from sdk.inference import OnnxLLM

    llm = OnnxLLM("onnx/qwen3-8b")
    print(llm.generate("Explain what a load balancer does."))

Dependencies (CPU-only, lightweight):
    pip install onnxruntime-genai transformers
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GenerationConfig:
    """Decoding parameters. Defaults to deterministic (greedy) generation."""
    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_strings: list[str] = field(default_factory=list)
    # Reasoning models (e.g. Qwen3) emit a long <think>...</think> block before
    # the answer. Set to False to skip that block so the model answers directly
    # (much cheaper on CPU); ignored by templates that don't support it.
    enable_thinking: bool = True


class OnnxLLM:
    """Load a quantized ONNX causal-LM and generate text on CPU.

    Parameters
    ----------
    model_dir:
        Directory produced by ``scripts/40_export_onnx.sh`` - contains the
        quantized ``model.onnx`` graph, ``genai_config.json`` and the
        tokenizer/config files.
    num_threads:
        Intra-op thread count for ONNX Runtime. Defaults to the CPU count
        (capped at 16 to match the Dev Box). Applied as a best-effort config
        overlay; if the installed onnxruntime-genai does not support it the
        value baked into ``genai_config.json`` is used instead.
    system_prompt:
        Optional system message prepended to every chat turn.
    """

    def __init__(
        self,
        model_dir: str,
        num_threads: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        # Imported lazily so importing this module is cheap and error messages
        # are actionable if deps are missing.
        try:
            import onnxruntime_genai as og
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OnnxLLM requires 'onnxruntime-genai' and 'transformers'. "
                "Install with: pip install onnxruntime-genai transformers"
            ) from exc

        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        self._og = og
        threads = num_threads or min(os.cpu_count() or 4, 16)
        self._num_threads = threads

        config = og.Config(model_dir)
        # Force CPU: drop any GPU providers baked into genai_config.json.
        try:
            config.clear_providers()
        except AttributeError:  # pragma: no cover - very old genai builds
            pass
        # Best-effort intra-op thread override (ignored if unsupported).
        try:
            config.overlay(
                '{"model":{"decoder":{"session_options":'
                f'{{"intra_op_num_threads":{threads}}}}}}}')
        except Exception:  # pragma: no cover - overlay is best-effort
            pass

        self.model = og.Model(config)
        # transformers tokenizer drives chat-template formatting and decoding;
        # onnxruntime-genai consumes raw token ids, so we don't need its own
        # tokenizer here.
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.system_prompt = system_prompt

    def _encode(self, prompt: str, enable_thinking: bool = True) -> list[int]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        if self.tokenizer.chat_template:
            try:
                ids = self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=enable_thinking)
            except TypeError:
                # Template doesn't accept enable_thinking; use it as-is.
                ids = self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True)
        else:
            ids = self.tokenizer.encode(prompt)
        return list(ids)

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate a completion for a single prompt and return the new text."""
        og = self._og
        cfg = config or GenerationConfig()
        input_ids = self._encode(prompt, cfg.enable_thinking)

        params = og.GeneratorParams(self.model)
        search = dict(
            max_length=len(input_ids) + cfg.max_new_tokens,
            do_sample=cfg.do_sample,
            repetition_penalty=cfg.repetition_penalty,
        )
        if cfg.do_sample:
            search.update(temperature=cfg.temperature, top_p=cfg.top_p)
        params.set_search_options(**search)

        generator = og.Generator(self.model, params)
        generator.append_tokens(input_ids)

        new_tokens: list[int] = []
        while not generator.is_done():
            generator.generate_next_token()
            tok = generator.get_next_tokens()[0]
            new_tokens.append(int(tok))
            if len(new_tokens) >= cfg.max_new_tokens:
                break
            if cfg.stop_strings:
                text = self.tokenizer.decode(
                    new_tokens, skip_special_tokens=True)
                if any(s in text for s in cfg.stop_strings):
                    break

        text = self.tokenizer.decode(
            new_tokens, skip_special_tokens=True).strip()
        for s in cfg.stop_strings:
            idx = text.find(s)
            if idx != -1:
                text = text[:idx].rstrip()
                break
        return text

    def batch_generate(
        self,
        prompts: list[str],
        config: Optional[GenerationConfig] = None,
    ) -> list[str]:
        """Convenience wrapper: generate for a list of prompts sequentially."""
        return [self.generate(p, config) for p in prompts]

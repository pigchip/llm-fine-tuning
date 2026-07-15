"""Structured schema, load/save and helpers for the QDoRA training configs.

The Train page renders a form from FIELDS (each with a tooltip) instead of a raw
YAML editor. dump() regenerates a grouped, commented YAML while preserving every
key present in the config (unknown keys are kept at the end), so nothing is lost.
"""
from __future__ import annotations

import math
from pathlib import Path

import yaml

# Groups of editable fields. Each field: key, kind and metadata.
# kind is one of: "select", "int", "float", "bool".
FIELDS: list[dict] = [
    {
        "group": "Method / QDoRA",
        "fields": [
            {"key": "use_dora", "kind": "bool", "label": "Use DoRA",
             "help": "The 'Do' in QDoRA. DoRA decomposes weights into magnitude "
                     "and direction for higher quality than plain LoRA. Turn off "
                     "for standard QLoRA."},
            {"key": "lora_rank", "kind": "int", "label": "LoRA rank",
             "min": 1, "max": 256, "step": 1,
             "help": "Rank of the low-rank adapters. Higher = more capacity and "
                     "VRAM. Typical 8 to 64. Keep in sync across both models for "
                     "a fair comparison."},
            {"key": "lora_alpha", "kind": "int", "label": "LoRA alpha",
             "min": 1, "max": 512, "step": 1,
             "help": "Scaling factor for the adapters (effective scale = "
                     "alpha / rank). Commonly set to 2x the rank."},
            {"key": "lora_dropout", "kind": "float", "label": "LoRA dropout",
             "min": 0.0, "max": 0.9, "step": 0.01, "format": "%.2f",
             "help": "Dropout applied inside the adapters for regularization. "
                     "0.05 is a safe default; raise if overfitting."},
            {"key": "lora_target", "kind": "select", "label": "LoRA target",
             "choices": ["all", "q_proj,v_proj", "q_proj,k_proj,v_proj,o_proj"],
             "help": "Which linear layers get adapters. 'all' = every linear "
                     "layer (PEFT 'all-linear'), best quality for QDoRA."},
        ],
    },
    {
        "group": "Quantization",
        "fields": [
            {"key": "quantization_bit", "kind": "select",
             "label": "Quantization bits", "choices": [4, 8],
             "help": "The 'Q' in QDoRA. 4-bit NF4 is the standard QLoRA setting "
                     "and keeps the 8B/14B base within 32 GB VRAM. 8-bit uses "
                     "more memory."},
            {"key": "double_quantization", "kind": "bool",
             "label": "Double quantization",
             "help": "Quantizes the quantization constants too, saving a bit "
                     "more VRAM at no real quality cost. Recommended on."},
            {"key": "quantization_method", "kind": "select",
             "label": "Quantization method", "choices": ["bnb", "hqq", "eetq"],
             "help": "Backend for on-the-fly quantization. 'bnb' (bitsandbytes "
                     "NF4) is required for QDoRA in LLaMA-Factory."},
        ],
    },
    {
        "group": "Acceleration",
        "fields": [
            {"key": "flash_attn", "kind": "select", "label": "Flash attention",
             "choices": ["fa2", "auto", "sdpa", "disabled"],
             "help": "Attention kernel. 'fa2' (FlashAttention 2) is fastest on "
                     "the RTX 5090. Use 'sdpa' or 'disabled' if fa2 is missing."},
            {"key": "use_unsloth", "kind": "bool", "label": "Use Unsloth",
             "help": "WARNING: Unsloth's pre-quantized checkpoints are "
                     "incompatible with DoRA in LLaMA-Factory. Keep OFF for "
                     "QDoRA correctness."},
            {"key": "bf16", "kind": "bool", "label": "bf16",
             "help": "Train compute dtype in bfloat16. Recommended on Ada/"
                     "Blackwell GPUs like the 5090."},
            {"key": "gradient_checkpointing", "kind": "bool",
             "label": "Gradient checkpointing",
             "help": "Recomputes activations in the backward pass to save VRAM "
                     "at a small speed cost. Recommended on for large models."},
        ],
    },
    {
        "group": "Dataset",
        "fields": [
            {"key": "cutoff_len", "kind": "int", "label": "Cutoff length",
             "min": 128, "max": 8192, "step": 128,
             "help": "Max sequence length in tokens. Longer needs more VRAM. "
                     "Lower to 1536 if you hit OOM on Phi-4."},
            {"key": "max_samples", "kind": "int", "label": "Max samples",
             "min": 1, "max": 1000000, "step": 100,
             "help": "Upper bound on training examples used. Set high to use the "
                     "whole dataset."},
            {"key": "preprocessing_num_workers", "kind": "int",
             "label": "Preprocessing workers", "min": 1, "max": 32, "step": 1,
             "help": "CPU workers for tokenizing/caching the dataset. Around the "
                     "number of physical cores works well."},
        ],
    },
    {
        "group": "Train",
        "fields": [
            {"key": "per_device_train_batch_size", "kind": "int",
             "label": "Batch size (per device)", "min": 1, "max": 64, "step": 1,
             "help": "Micro-batch per GPU step. Effective batch = this x "
                     "gradient accumulation. Lower to 1 if you hit OOM."},
            {"key": "gradient_accumulation_steps", "kind": "int",
             "label": "Gradient accumulation", "min": 1, "max": 128, "step": 1,
             "help": "Steps accumulated before an optimizer update. Raise this "
                     "when you lower batch size to keep the effective batch."},
            {"key": "learning_rate", "kind": "float", "label": "Learning rate",
             "min": 0.0, "max": 1.0, "step": 0.00001, "format": "%.6f",
             "help": "Optimizer learning rate. 1e-4 is a common QLoRA/QDoRA "
                     "default. Too high can destabilize training."},
            {"key": "num_train_epochs", "kind": "float", "label": "Epochs",
             "min": 0.1, "max": 100.0, "step": 0.5, "format": "%.1f",
             "help": "Full passes over the training set. 3 epochs is a typical "
                     "starting point for instruction tuning."},
            {"key": "lr_scheduler_type", "kind": "select",
             "label": "LR scheduler",
             "choices": ["cosine", "linear", "constant",
                         "constant_with_warmup", "polynomial", "inverse_sqrt"],
             "help": "How the learning rate decays over training. 'cosine' is a "
                     "robust default."},
            {"key": "warmup_ratio", "kind": "float", "label": "Warmup ratio",
             "min": 0.0, "max": 0.5, "step": 0.01, "format": "%.2f",
             "help": "Fraction of steps spent linearly warming up the LR from 0. "
                     "0.03 (3%) is common."},
            {"key": "seed", "kind": "int", "label": "Seed",
             "min": 0, "max": 2147483647, "step": 1,
             "help": "Random seed for reproducibility. Keep identical across "
                     "both models for a fair comparison."},
            {"key": "max_grad_norm", "kind": "float", "label": "Max grad norm",
             "min": 0.0, "max": 10.0, "step": 0.1, "format": "%.1f",
             "help": "Gradient clipping threshold to prevent exploding "
                     "gradients. 1.0 is standard."},
        ],
    },
    {
        "group": "Logging & Eval",
        "fields": [
            {"key": "logging_steps", "kind": "int", "label": "Logging steps",
             "min": 1, "max": 10000, "step": 1,
             "help": "How often (in steps) to log training loss."},
            {"key": "save_steps", "kind": "int", "label": "Save steps",
             "min": 1, "max": 100000, "step": 10,
             "help": "How often (in steps) to write a checkpoint. Each save "
                     "pauses training briefly."},
            {"key": "eval_strategy", "kind": "select", "label": "Eval strategy",
             "choices": ["steps", "epoch", "no"],
             "help": "When to run validation: every N steps, once per epoch, or "
                     "never."},
            {"key": "eval_steps", "kind": "int", "label": "Eval steps",
             "min": 1, "max": 100000, "step": 10,
             "help": "How often (in steps) to evaluate when eval strategy is "
                     "'steps'."},
            {"key": "per_device_eval_batch_size", "kind": "int",
             "label": "Eval batch size", "min": 1, "max": 64, "step": 1,
             "help": "Micro-batch per GPU used during validation."},
            {"key": "plot_loss", "kind": "bool", "label": "Plot loss",
             "help": "Write the training loss curve so it can be charted."},
        ],
    },
]

# Order used to regenerate a grouped YAML. Keys not listed here are appended at
# the end so nothing is ever dropped on save.
_SECTIONS: list[tuple[str, list[str]]] = [
    ("model", ["model_name_or_path", "trust_remote_code"]),
    ("method", ["stage", "do_train", "finetuning_type", "use_dora",
                "lora_rank", "lora_alpha", "lora_dropout", "lora_target"]),
    ("quantization", ["quantization_bit", "quantization_method",
                      "double_quantization"]),
    ("acceleration", ["use_unsloth", "flash_attn"]),
    ("dataset", ["dataset", "eval_dataset", "dataset_dir", "template",
                 "cutoff_len", "max_samples", "overwrite_cache",
                 "preprocessing_num_workers"]),
    ("output", ["output_dir", "logging_steps", "save_steps", "plot_loss",
                "overwrite_output_dir", "report_to"]),
    ("train", ["per_device_train_batch_size", "gradient_accumulation_steps",
               "learning_rate", "num_train_epochs", "lr_scheduler_type",
               "warmup_ratio", "bf16", "seed", "gradient_checkpointing",
               "max_grad_norm"]),
    ("eval", ["val_size", "per_device_eval_batch_size", "eval_strategy",
              "eval_steps"]),
]

_INLINE = {
    "use_dora": "DoRA (the Do in QDoRA)",
    "lora_target": "all = all linear layers (PEFT all-linear)",
    "quantization_bit": "the Q in QDoRA",
    "quantization_method": "bitsandbytes NF4",
    "use_unsloth": "keep false: incompatible with DoRA",
    "gradient_accumulation_steps": "effective batch = bsz x accum",
    "val_size": "use an explicit eval_dataset instead",
}

# Fields shown read-only (managed by the model registry / pipeline).
READONLY_KEYS = [
    "model_name_or_path", "template", "dataset", "eval_dataset",
    "dataset_dir", "stage", "do_train", "finetuning_type",
]

_EDITABLE_KEYS = {f["key"] for group in FIELDS for f in group["fields"]}


def load(path: Path | str) -> dict:
    """Parse a training YAML config into a plain dict."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, float):
        text = repr(value)
        return text
    if isinstance(value, int):
        return str(value)
    text = str(value)
    if text == "" or any(ch in text for ch in ":#{}[],&*!|>'\"%@`") \
            or text != text.strip():
        return yaml.safe_dump(text, default_flow_style=True).strip()
    return text


def dump(cfg: dict) -> str:
    """Render cfg as a grouped, commented YAML string, preserving every key."""
    lines: list[str] = [
        "# =====================================================================",
        "# QDoRA training config (generated by the Train page form).",
        "# QDoRA = 4-bit NF4 quantization (QLoRA) + DoRA (use_dora: true).",
        "# Edit here or use the structured form; both write this file.",
        "# =====================================================================",
    ]
    emitted: set[str] = set()
    for title, keys in _SECTIONS:
        present = [k for k in keys if k in cfg]
        if not present:
            continue
        lines.append(f"\n### {title}")
        for key in present:
            comment = _INLINE.get(key)
            suffix = f"  # {comment}" if comment else ""
            lines.append(f"{key}: {_scalar(cfg[key])}{suffix}")
            emitted.add(key)

    leftover = [k for k in cfg if k not in emitted]
    if leftover:
        lines.append("\n### other")
        for key in leftover:
            lines.append(f"{key}: {_scalar(cfg[key])}")

    return "\n".join(lines) + "\n"


def save(path: Path | str, cfg: dict) -> None:
    Path(path).write_text(dump(cfg), encoding="utf-8")


def effective_batch(cfg: dict) -> int:
    bsz = int(cfg.get("per_device_train_batch_size", 1) or 1)
    accum = int(cfg.get("gradient_accumulation_steps", 1) or 1)
    return max(1, bsz * accum)


def estimated_steps(cfg: dict, n_train: int) -> int:
    """Approximate total optimizer steps for the current settings."""
    if n_train <= 0:
        return 0
    eff = effective_batch(cfg)
    epochs = float(cfg.get("num_train_epochs", 1) or 1)
    per_epoch = math.ceil(n_train / eff)
    return int(per_epoch * epochs)

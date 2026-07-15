#!/usr/bin/env bash
# =====================================================================
# 20_merge_adapter.sh - Merge a QDoRA adapter into a full (fp16) model.
#
# QDoRA trains in 4-bit, but merging must be done against the base model
# loaded in full precision (no quantization_bit) so the DoRA/LoRA weights
# fold in cleanly. The merged model is what we later export to ONNX.
#
# Usage:
#   scripts/20_merge_adapter.sh qwen3   # -> merged/qwen3-8b
#   scripts/20_merge_adapter.sh phi4    # -> merged/phi4
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="${VENV_DIR:-$HOME/.venvs/agent-train}"
if [[ -z "${VIRTUAL_ENV:-}" && -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

WHICH="${1:-}"
ADAPTER_OVERRIDE="${2:-}"
OUT_OVERRIDE="${3:-}"
case "$WHICH" in
  qwen3)
    BASE="Qwen/Qwen3-8B"; TEMPLATE="qwen"
    ADAPTER="saves/qwen3-8b-qdora"; OUT="merged/qwen3-8b" ;;
  phi4)
    BASE="microsoft/phi-4"; TEMPLATE="phi"
    ADAPTER="saves/phi4-qdora"; OUT="merged/phi4" ;;
  *)
    echo "Usage: $0 {qwen3|phi4} [adapter_dir] [out_dir]"; exit 1 ;;
esac

# Optional overrides so a custom-named training run can be merged.
[[ -n "$ADAPTER_OVERRIDE" ]] && ADAPTER="$ADAPTER_OVERRIDE"
[[ -n "$OUT_OVERRIDE" ]] && OUT="$OUT_OVERRIDE"

[[ -d "$ADAPTER" ]] || { echo "ERROR: adapter not found at $ADAPTER - train first."; exit 1; }
mkdir -p "$OUT"

echo "==> Merging $ADAPTER into $BASE -> $OUT"
llamafactory-cli export \
  --model_name_or_path "$BASE" \
  --adapter_name_or_path "$ADAPTER" \
  --template "$TEMPLATE" \
  --finetuning_type lora \
  --export_dir "$OUT" \
  --export_size 5 \
  --export_legacy_format false \
  --trust_remote_code true

echo "==> Merged model written to $OUT/"

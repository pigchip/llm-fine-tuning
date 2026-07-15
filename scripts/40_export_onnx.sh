#!/usr/bin/env bash
# =====================================================================
# 40_export_onnx.sh - Export the SELECTED merged model to ONNX quantized
# for CPU inference on the Microsoft Dev Box.
#
# Toolchain: onnxruntime-genai model builder (Microsoft's LLM -> ONNX tool).
#   - Streams weights from the HF checkpoint and writes a quantized ONNX
#     graph directly. INT4 weights with INT8 compute (int4_accuracy_level=4,
#     the CPU default), which is the recommended format for LLM CPU inference.
#   - Produces model.onnx (+ external data), genai_config.json and the
#     tokenizer, ready to run with the onnxruntime-genai runtime.
#
# Why not optimum-cli: exporting the full FP32 graph and reloading it with
# onnx.load(load_external_data=True) blows past protobuf's 2GB-per-field
# limit for 8B models (embed_tokens weight alone is ~2.4GB) and fails with
# OSError [Errno 12] regardless of available RAM/swap. The genai builder
# avoids that reload entirely.
#
# Usage:
#   scripts/40_export_onnx.sh merged/qwen3-8b onnx/qwen3-8b
#   scripts/40_export_onnx.sh merged/phi4     onnx/phi4
#
# Env:
#   GENAI_PRECISION  weight precision (default: int4). One of int4|fp16|fp32|bf16.
#   GENAI_CACHE      temp/cache dir (default: ~/.cache/genai_build on native FS,
#                    to avoid slow/broken large-file I/O on /mnt/c drvfs).
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="${VENV_DIR:-$HOME/.venvs/agent-train}"
if [[ -z "${VIRTUAL_ENV:-}" && -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

SRC="${1:?Usage: $0 <merged_model_dir> <onnx_out_dir>}"
OUT="${2:?Usage: $0 <merged_model_dir> <onnx_out_dir>}"
PRECISION="${GENAI_PRECISION:-int4}"
CACHE_DIR="${GENAI_CACHE:-$HOME/.cache/genai_build}"

[[ -d "$SRC" ]] || { echo "ERROR: model dir not found: $SRC"; exit 1; }

mkdir -p "$OUT" "$CACHE_DIR"

echo "==> [1/1] Building ${PRECISION} CPU ONNX from $SRC -> $OUT (onnxruntime-genai)"
echo "    cache dir: $CACHE_DIR"
python -m onnxruntime_genai.models.builder \
  -i "$SRC" \
  -o "$OUT" \
  -p "$PRECISION" \
  -e cpu \
  -c "$CACHE_DIR"

echo "==> Done. Quantized ONNX model at $OUT/"
echo "    Contains model.onnx (+ data), genai_config.json and tokenizer."
echo "    Ship the whole $OUT/ folder to the Dev Box and run it with the"
echo "    onnxruntime-genai runtime (see sdk/inference.py)."

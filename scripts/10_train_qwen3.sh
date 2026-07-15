#!/usr/bin/env bash
# =====================================================================
# 10_train_qwen3.sh - QDoRA fine-tune Qwen3-8B on the RTX 5090.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

: "${HF_TOKEN:?Set HF_TOKEN (export HF_TOKEN=hf_xxx) before training.}"

# Activate venv if present and not already active.
VENV_DIR="${VENV_DIR:-$HOME/.venvs/agent-train}"
if [[ -z "${VIRTUAL_ENV:-}" && -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

echo "==> Verifying processed data exists..."
for f in data/processed/train.jsonl data/processed/val.jsonl; do
  [[ -s "$f" ]] || { echo "ERROR: missing $f - run the data scripts first."; exit 1; }
done

echo "==> Starting QDoRA training: Qwen3-8B"
python scripts/train.py configs/qwen3_qdora.yaml

echo "==> Done. Adapter saved under saves/qwen3-8b-qdora/"

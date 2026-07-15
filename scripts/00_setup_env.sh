#!/usr/bin/env bash
# =====================================================================
# 00_setup_env.sh - Create venv, install deps, and sanity-check CUDA.
# Target: Linux / WSL2 on the RTX 5090 training box.
# =====================================================================
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/agent-train}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

echo "==> Using Python: $PYTHON_BIN"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON_BIN not found. Install Python 3.11 or 3.12."
  echo "       (System Python 3.13/3.14 is NOT supported by the ML stack.)"
  exit 1
fi

# --- Guard against unsupported Python versions ---
"$PYTHON_BIN" - <<'PY'
import sys
maj, minf = sys.version_info[:2]
if (maj, minf) not in [(3, 11), (3, 12)]:
    raise SystemExit(f"ERROR: Python {maj}.{minf} detected. Use 3.11 or 3.12.")
print(f"OK: Python {maj}.{minf}")
PY

echo "==> Creating virtual environment at $VENV_DIR"
"$PYTHON_BIN" -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip wheel setuptools

# Pin the torch trio to a single version so torch/vision/audio never drift.
# (Deps like unsloth can otherwise downgrade torch while torchaudio stays put,
#  producing an ABI-mismatch crash at `import torchaudio`.)
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"

echo "==> Installing PyTorch $TORCH_VERSION (Blackwell / CUDA 12.8) from $TORCH_INDEX"
pip install --index-url "$TORCH_INDEX" \
  "torch==$TORCH_VERSION" "torchvision==0.25.0" "torchaudio==$TORCH_VERSION"

echo "==> Installing project requirements"
pip install -r requirements.txt

echo "==> Reconciling torch trio (guard against dependency-driven drift)"
pip install --index-url "$TORCH_INDEX" \
  "torch==$TORCH_VERSION" "torchvision==0.25.0" "torchaudio==$TORCH_VERSION"

echo "==> CUDA / GPU sanity check"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    cap = torch.cuda.get_device_capability(0)
    print("compute capability:", f"sm_{cap[0]}{cap[1]}")
    if cap[0] < 12:
        print("WARNING: expected sm_120 (Blackwell) for RTX 5090.")
else:
    print("WARNING: CUDA not available. Training requires the GPU.")
PY

echo ""
echo "==> Done. Activate later with: source $VENV_DIR/bin/activate"
echo "    Set your Hugging Face token: export HF_TOKEN=hf_xxx"

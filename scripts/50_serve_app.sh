#!/usr/bin/env bash
# Launch the Streamlit frontend for the QDoRA pipeline.
# Runs inside WSL, in the project venv. Access from Windows at
# http://localhost:8501 (WSL2 forwards localhost automatically).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$HOME/.venvs/agent-train}"
if [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
else
    echo "WARNING: venv not found at $VENV_DIR; using current Python."
fi

# Install the (additive) frontend deps if missing.
if ! python -c "import streamlit, fitz" >/dev/null 2>&1; then
    echo "Installing frontend dependencies (streamlit, pymupdf) ..."
    pip install -q -r app/requirements.txt
fi

PORT="${APP_PORT:-8501}"
echo "Starting Streamlit on http://localhost:${PORT} ..."
exec streamlit run app/Home.py \
    --server.port "$PORT" \
    --server.headless true \
    --server.address 0.0.0.0 \
    --browser.gatherUsageStats false

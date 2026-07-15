#!/usr/bin/env bash
# =====================================================================
# 52_serve_terminal.sh - Serve an interactive web terminal (ttyd) inside
# WSL, bound to localhost, so the app can embed a REAL terminal via iframe.
#
# Used for interactive steps that cannot be scripted (e.g. `copilot` then
# `/login`, a full-screen device-code TUI). Installs the ttyd static binary
# sudo-free into ~/.local/bin when missing.
#
# Env:
#   TERMINAL_PORT   port to listen on (default 7681)
# =====================================================================
set -e

PORT="${TERMINAL_PORT:-7681}"
TTYD_VERSION="1.7.7"
LOCAL_BIN="$HOME/.local/bin"

find_ttyd() {
  command -v ttyd 2>/dev/null || { [ -x "$LOCAL_BIN/ttyd" ] && echo "$LOCAL_BIN/ttyd"; }
}

TTYD_BIN="$(find_ttyd || true)"

if [ -z "$TTYD_BIN" ]; then
  echo "==> ttyd not found; downloading static binary (no sudo) to $LOCAL_BIN"
  mkdir -p "$LOCAL_BIN"
  arch="$(uname -m)"
  case "$arch" in
    x86_64|amd64) asset="ttyd.x86_64" ;;
    aarch64|arm64) asset="ttyd.aarch64" ;;
    *) echo "ERROR: unsupported arch '$arch' for ttyd static binary." >&2; exit 1 ;;
  esac
  url="https://github.com/tsl0922/ttyd/releases/download/${TTYD_VERSION}/${asset}"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$LOCAL_BIN/ttyd"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$LOCAL_BIN/ttyd" "$url"
  else
    echo "ERROR: need curl or wget to download ttyd." >&2
    exit 1
  fi
  chmod +x "$LOCAL_BIN/ttyd"
  TTYD_BIN="$LOCAL_BIN/ttyd"
fi

echo "==> Using ttyd: $TTYD_BIN ($("$TTYD_BIN" --version 2>/dev/null || echo unknown))"
echo "==> Serving interactive terminal on http://127.0.0.1:${PORT} (localhost only)"

# -W  : writable (allow keyboard input)
# -i  : bind interface (localhost only)
# -p  : port
# Launch a login shell so PATH / nvm / venv are available.
exec "$TTYD_BIN" -W -i 127.0.0.1 -p "$PORT" bash -l

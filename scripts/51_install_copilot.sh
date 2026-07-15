#!/usr/bin/env bash
# =====================================================================
# 51_install_copilot.sh - Install the GitHub Copilot CLI inside WSL
# WITHOUT sudo (via nvm + npm), then link node and copilot into the active
# venv bin so the already-running Streamlit app can detect them.
#
# NOTE: sign-in is interactive (device-code flow) and CANNOT be scripted.
# After this finishes, run `copilot` then `/login` in a WSL terminal, then
# click "Re-check login" in the app.
# =====================================================================
set -e

# A copilot on PATH may be the Windows npm shim (under /mnt/*), which fails in
# WSL with "exec: node: not found". Only treat a WORKING, non-Windows copilot as
# already installed.
existing="$(command -v copilot 2>/dev/null || true)"
case "$existing" in
  ""|/mnt/*) ;;  # not installed, or Windows shim: continue installing
  *)
    if "$existing" --version >/dev/null 2>&1; then
      echo "==> copilot already installed: $("$existing" --version 2>/dev/null || echo present)"
      exit 0
    fi
    ;;
esac

NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
export NVM_DIR

need_node=1
if command -v node >/dev/null 2>&1; then
  major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
  if [ "${major:-0}" -ge 22 ]; then need_node=0; fi
fi

if [ "$need_node" -eq 1 ]; then
  echo "==> Installing Node 22 via nvm (no sudo required)"
  if [ ! -s "$NVM_DIR/nvm.sh" ]; then
    curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
  fi
  # shellcheck disable=SC1091
  . "$NVM_DIR/nvm.sh"
  nvm install 22
  nvm use 22
else
  echo "==> Node $(node -v) already satisfies >= 22"
  # shellcheck disable=SC1091
  [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh" || true
fi

echo "==> Installing @github/copilot via npm (global)"
npm install -g @github/copilot

# Resolve the freshly installed (Linux) copilot from the npm global prefix so we
# never pick up the Windows shim that may still be on PATH.
NPM_PREFIX="$(npm prefix -g 2>/dev/null || true)"
COPILOT_BIN=""
if [ -n "$NPM_PREFIX" ] && [ -x "$NPM_PREFIX/bin/copilot" ]; then
  COPILOT_BIN="$NPM_PREFIX/bin/copilot"
else
  cand="$(command -v copilot 2>/dev/null || true)"
  case "$cand" in /mnt/*) cand="" ;; esac
  COPILOT_BIN="$cand"
fi
NODE_BIN="$(command -v node || true)"
if [ -z "$COPILOT_BIN" ]; then
  echo "ERROR: copilot not found on PATH after install." >&2
  exit 1
fi

# Link into ~/.local/bin (on the PATH of interactive login shells, e.g. the
# embedded terminal) AND the active venv bin (on the running app's PATH), so both
# the terminal and the auth probe find the Linux copilot without a restart.
TARGET_DIRS="$HOME/.local/bin"
if [ -n "${VIRTUAL_ENV:-}" ] && [ -d "$VIRTUAL_ENV/bin" ]; then
  TARGET_DIRS="$TARGET_DIRS $VIRTUAL_ENV/bin"
fi
for dir in $TARGET_DIRS; do
  mkdir -p "$dir"
  ln -sf "$COPILOT_BIN" "$dir/copilot"
  [ -n "$NODE_BIN" ] && ln -sf "$NODE_BIN" "$dir/node"
  echo "==> Linked copilot -> $dir/copilot"
done
echo "==> Installed: $("$COPILOT_BIN" --version 2>/dev/null || echo present)"

echo
echo "NEXT STEP (manual, interactive): in the embedded terminal (or a WSL shell) run:"
echo "    copilot        # then type /login and follow the device flow"
echo "If the terminal was already open, run 'hash -r' or open a new one first."
echo "Then return to the app and click 'Re-check login'."

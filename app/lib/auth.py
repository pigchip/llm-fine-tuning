"""Copilot CLI authentication gate for Streamlit pages."""
from __future__ import annotations

import shutil
import subprocess
from datetime import datetime

from lib import discovery as D

REPO_ROOT = D.REPO_ROOT
AUTH_MARKERS = (
    "not logged in",
    "please log in",
    "authentication",
    "unauthenticated",
    "sign in",
    "/login",
)
READY_PROMPT = "Reply with the single word READY and nothing else."


def copilot_bin() -> str:
    return shutil.which("copilot") or "copilot"


def _checked_at() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _result(authenticated: bool, detail: str) -> dict:
    return {
        "authenticated": authenticated,
        "detail": detail,
        "checked_at": _checked_at(),
    }


def probe(timeout=30, copilot_bin=None) -> dict:
    binary = copilot_bin or globals()["copilot_bin"]()
    if shutil.which(binary) is None:
        return _result(False, "copilot CLI not found on PATH")

    cmd = [
        binary,
        "-p",
        READY_PROMPT,
        "-s",
        "--no-color",
        "--allow-all-tools",
        "--no-ask-user",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(REPO_ROOT),
        )
    except FileNotFoundError:
        return _result(False, "copilot CLI not found on PATH")
    except subprocess.TimeoutExpired:
        return _result(False, f"copilot CLI probe timed out after {timeout} seconds")

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    combined = f"{stdout}\n{stderr}".lower()
    has_auth_failure = any(marker in combined for marker in AUTH_MARKERS)
    authenticated = proc.returncode == 0 and bool(stdout) and not has_auth_failure

    if authenticated:
        detail = stdout
    elif has_auth_failure:
        detail = "copilot CLI is not authenticated"
    elif proc.returncode != 0:
        detail = stderr or stdout or f"copilot CLI exited with code {proc.returncode}"
    else:
        detail = "copilot CLI returned no output"
    return _result(authenticated, detail)


def cli_status(force=False, timeout=30) -> dict:
    import streamlit as st  # noqa: PLC0415

    if force or "cli_auth" not in st.session_state:
        st.session_state["cli_auth"] = probe(timeout=timeout)
    return st.session_state["cli_auth"]


def require_login(feature: str = "this feature") -> bool:
    import streamlit as st  # noqa: PLC0415

    status = cli_status()
    if status.get("authenticated"):
        return True

    st.warning(f"🔒 {feature} is locked until the Copilot CLI is authenticated.")
    st.error(status.get("detail") or "Copilot CLI authentication is required.")
    st.markdown(
        "This app runs inside WSL and checks the `copilot` CLI there (not the "
        "Windows copy). Install and sign in **inside the WSL Ubuntu shell**:")
    st.code(
        "# 1. Install Node 22+ and the Copilot CLI (once)\n"
        "curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -\n"
        "sudo apt-get install -y nodejs\n"
        "npm install -g @github/copilot\n\n"
        "# 2. Sign in\n"
        "copilot            # then type /login inside the CLI and follow the device flow\n"
        "copilot --version  # verify it is on PATH",
        language="bash")
    st.caption("Already installed? Just run `copilot` then `/login` in WSL, then "
               "click Re-check below.")
    with st.expander("Open embedded terminal (run copilot / login here)"):
        from lib import terminal as _term  # noqa: PLC0415
        _term.render(key_prefix=f"term_auth_{feature}")
    if st.button("Re-check login", key=f"cli_auth_recheck_{feature}"):
        cli_status(force=True)
        st.rerun()
    return False


def sidebar_status():
    import streamlit as st  # noqa: PLC0415

    status = cli_status()
    with st.sidebar:
        if status.get("authenticated"):
            st.success("Signed in (Copilot CLI)")
        else:
            st.error("Locked - CLI not authenticated")
        if st.button("Re-check", key="cli_auth_sidebar_recheck"):
            cli_status(force=True)
            st.rerun()

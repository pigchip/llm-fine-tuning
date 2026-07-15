"""Embedded interactive terminal (ttyd) for the Streamlit app.

Some steps cannot be scripted because they are full-screen interactive TUIs,
above all `copilot` then `/login` (a device-code flow). This helper runs a
`ttyd` web terminal inside WSL, bound to localhost, and embeds it in the app
via an iframe so the user can complete those steps without leaving the app.

The terminal server is a detached job managed by the runner registry, so it
survives Streamlit reruns and page navigation.
"""
from __future__ import annotations

import socket

from lib import runner as R

TERMINAL_JOB = "terminal"
TERMINAL_PORT = 7681
TERMINAL_HOST = "127.0.0.1"


def terminal_url(port: int = TERMINAL_PORT) -> str:
    return f"http://localhost:{port}"


def _port_open(port: int = TERMINAL_PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((TERMINAL_HOST, port)) == 0


def is_running() -> bool:
    job = R.load_jobs().get(TERMINAL_JOB)
    return R.job_status(job) == "running"


def ensure_running(port: int = TERMINAL_PORT) -> dict:
    return R.launch_detached(
        TERMINAL_JOB,
        ["bash", "scripts/52_serve_terminal.sh"],
        env=R.build_env({"TERMINAL_PORT": port}),
    )


def stop() -> bool:
    return R.stop_job(TERMINAL_JOB)


def render(height: int = 480, key_prefix: str = "term", port: int = TERMINAL_PORT):
    """Render Start/Stop controls and, when up, an embedded terminal iframe."""
    import streamlit as st  # noqa: PLC0415
    import streamlit.components.v1 as components  # noqa: PLC0415

    running = is_running()
    cols = st.columns([1, 1, 2])
    with cols[0]:
        if not running and st.button("Start terminal", key=f"{key_prefix}_start"):
            ensure_running(port)
            st.rerun()
    with cols[1]:
        if running and st.button("Stop terminal", key=f"{key_prefix}_stop"):
            stop()
            st.rerun()
    with cols[2]:
        if st.button("Refresh", key=f"{key_prefix}_refresh"):
            st.rerun()

    if not running:
        st.caption(
            "The embedded terminal runs `ttyd` inside WSL on localhost only. "
            "First start downloads the ttyd binary and may take a few seconds; "
            "click Refresh if it does not appear.")
        return

    if not _port_open(port):
        st.info(
            "Terminal server is starting (first run downloads ttyd). "
            "Click Refresh in a moment.")
        return

    st.caption(
        f"Interactive terminal on {terminal_url(port)} (localhost only). "
        "Run `copilot`, then type `/login` and follow the device flow.")
    components.iframe(terminal_url(port), height=height, scrolling=True)

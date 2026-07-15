"""Subprocess orchestration for the Streamlit app.

Two execution modes:

  * run_and_stream(cmd, placeholder=...) - BLOCKING; streams combined output to
    a Streamlit placeholder (anything with a `.code(str)` method). Use for short
    steps (data prep, evaluate, judge, report).

  * launch_detached(name, cmd) - starts a job in its own session that survives
    Streamlit reruns / navigation, logging to logs/<name>.log. Use for the long
    GPU steps (train, merge, export). The job registry is persisted to
    logs/jobs.json so status survives a full app restart. Pages poll with
    load_jobs() / job_status() / tail() and can stop with stop_job().

All commands run with cwd = REPO_ROOT and inherit the current (venv) env.
The app is designed to run inside WSL, so bash + POSIX process groups exist.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

from lib import discovery as D

JOBS_FILE = D.LOGS / "jobs.json"


def build_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    if extra:
        env.update({k: str(v) for k, v in extra.items() if v is not None})
    return env


def _as_list(cmd) -> list[str]:
    return shlex.split(cmd) if isinstance(cmd, str) else [str(c) for c in cmd]


# ---------------------------------------------------------------------------
# blocking, streamed execution
# ---------------------------------------------------------------------------
def run_and_stream(
    cmd,
    placeholder=None,
    env: dict | None = None,
    cwd: Path | None = None,
    tail_lines: int = 400,
    on_line=None,
) -> tuple[int, str]:
    """Run a command, streaming output to `placeholder.code(...)`.

    If `on_line` is provided, it is called with each raw output line (without the
    trailing newline) as it arrives. Errors raised by `on_line` are ignored so a
    faulty callback never breaks streaming.

    Returns (exit_code, full_output). Blocks until completion.
    """
    cmd_list = _as_list(cmd)
    proc = subprocess.Popen(
        cmd_list,
        cwd=str(cwd or D.REPO_ROOT),
        env=env or build_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        stripped = line.rstrip("\n")
        lines.append(stripped)
        if placeholder is not None:
            placeholder.code("\n".join(lines[-tail_lines:]) or "...")
        if on_line is not None:
            try:
                on_line(stripped)
            except Exception:
                pass
    proc.wait()
    text = "\n".join(lines)
    if placeholder is not None:
        placeholder.code("\n".join(lines[-tail_lines:]) or "(no output)")
    return proc.returncode, text


# ---------------------------------------------------------------------------
# detached jobs + registry
# ---------------------------------------------------------------------------
def load_jobs() -> dict:
    if not JOBS_FILE.exists():
        return {}
    try:
        return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_jobs(jobs: dict) -> None:
    D.LOGS.mkdir(parents=True, exist_ok=True)
    JOBS_FILE.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


def launch_detached(
    name: str,
    cmd,
    env: dict | None = None,
    cwd: Path | None = None,
) -> dict:
    """Start `cmd` detached; log to logs/<name>.log. Returns the job record.

    Refuses to start if a job of the same name is already running.
    """
    jobs = load_jobs()
    existing = jobs.get(name)
    if existing and job_status(existing) == "running":
        return existing

    D.LOGS.mkdir(parents=True, exist_ok=True)
    log = D.LOGS / f"{name}.log"
    exit_file = D.LOGS / f"{name}.exit"
    if exit_file.exists():
        exit_file.unlink()

    inner = " ".join(shlex.quote(c) for c in _as_list(cmd))
    wrapped = f'{inner} > {shlex.quote(str(log))} 2>&1; echo $? > {shlex.quote(str(exit_file))}'
    proc = subprocess.Popen(
        ["bash", "-lc", wrapped],
        cwd=str(cwd or D.REPO_ROOT),
        env=env or build_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    job = {
        "name": name,
        "cmd": _as_list(cmd),
        "pid": proc.pid,
        "log": str(log),
        "exit_file": str(exit_file),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    jobs[name] = job
    _save_jobs(jobs)
    return job


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def job_status(job: dict | None) -> str:
    """One of: running, done, failed, unknown."""
    if not job:
        return "unknown"
    exit_file = Path(job.get("exit_file", ""))
    if exit_file.exists():
        try:
            code = int(exit_file.read_text().strip() or "1")
        except ValueError:
            code = 1
        return "done" if code == 0 else "failed"
    pid = job.get("pid")
    if isinstance(pid, int) and _pid_alive(pid):
        return "running"
    return "unknown"


def job_exit_code(job: dict | None) -> int | None:
    if not job:
        return None
    exit_file = Path(job.get("exit_file", ""))
    if exit_file.exists():
        try:
            return int(exit_file.read_text().strip())
        except ValueError:
            return 1
    return None


def stop_job(name: str) -> bool:
    """Terminate a running detached job (its whole process group)."""
    jobs = load_jobs()
    job = jobs.get(name)
    if not job:
        return False
    pid = job.get("pid")
    if not isinstance(pid, int):
        return False
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(0.5)
        if _pid_alive(pid):
            os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            return False
    return True


def tail(path, n: int = 300) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        return "".join(lines[-n:])
    except OSError:
        return ""


# Progress patterns emitted by the various long-running jobs, checked in order.
# Each yields (done, total, label).
_PROG_PATTERNS = [
    (re.compile(r"Knowledge progress:\s*(\d+)\s*/\s*(\d+)"), "Knowledge pairs"),
    (re.compile(r"Knowledge doc\s*(\d+)\s*/\s*(\d+)"), "Knowledge docs"),
    (re.compile(r"Loading checkpoint shards:\s*\d+%\|[^|]*\|\s*(\d+)\s*/\s*(\d+)"),
     "Loading shards"),
    (re.compile(r"(?:\|\s*)?(\d+)\s*/\s*(\d+)\s*\[\d+:\d+<"), "Training steps"),
]

# Coarse phase markers of the form "==> [1/2] ..." used by export/merge.
_PHASE_RE = re.compile(r"==>\s*\[(\d+)\s*/\s*(\d+)\]\s*(.*)")


def progress_from_log(path, n: int = 400):
    """Best-effort (fraction, label) for a job by scanning its recent log.

    Returns None when no recognizable progress marker is present.
    """
    text = tail(path, n)
    if not text:
        return None
    best = None
    for line in text.splitlines():
        for rx, label in _PROG_PATTERNS:
            m = rx.search(line)
            if m:
                done, total = int(m.group(1)), int(m.group(2))
                if total > 0:
                    best = (min(done / total, 1.0), f"{label}: {done}/{total}")
                break
        pm = _PHASE_RE.search(line)
        if pm:
            done, total = int(pm.group(1)), int(pm.group(2))
            desc = pm.group(3).strip()
            if total > 0:
                best = (min(done / total, 1.0),
                        f"Phase {done}/{total}: {desc}"[:80])
    return best

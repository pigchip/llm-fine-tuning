"""Enterprise ingestion page for documents and training pairs."""
from __future__ import annotations

import sys
import re
import time
from datetime import datetime
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1] if Path(__file__).parent.name == "pages" else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))
sys.path.insert(0, str(_APP.parent))
from lib import discovery as D
from lib import runner as R
from lib import auth
from lib import terminal as _term
from lib import ui

import streamlit as st


st.set_page_config(page_title="Ingestion", page_icon="\U0001F4E5", layout="wide")
ui.page_loader()
st.title("\U0001F4E5 Enterprise ingestion")
st.caption(
    "Ingest websites, local content, archives, file drops, and Git repositories "
    "into a governed library for documents and optional Alpaca training pairs."
)
auth.sidebar_status()


def rel_path(path: Path) -> str:
    try:
        return path.relative_to(D.REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def to_wsl_path(p: str) -> str:
    """Convert a Windows path (C:\\...) to its WSL mount path (/mnt/c/...).

    The app runs inside WSL, so Windows-style paths a user pastes must be
    translated. Non-Windows paths are returned with separators normalized.
    """
    import re  # noqa: PLC0415

    p = p.strip().strip('"').strip("'")
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return p.replace("\\", "/")


def knowledge_controls(key_prefix: str) -> list[str]:
    with st.expander("Knowledge generation", expanded=True):
        use_knowledge = st.checkbox(
            "Also generate Alpaca training pairs (Copilot CLI)",
            value=True,
            key=f"{key_prefix}_knowledge",
            help="Uses the Copilot CLI to generate training pairs and may be slow.",
        )
        c1, c2 = st.columns(2)
        per_doc = c1.number_input(
            "Pairs per document", min_value=1, max_value=20, value=2, step=1,
            key=f"{key_prefix}_per_doc",
        )
        kn_limit = c2.number_input(
            "Document limit", min_value=1, max_value=10000, value=25, step=1,
            key=f"{key_prefix}_kn_limit",
        )
    if not use_knowledge:
        return []
    return ["--knowledge", "--per-doc", str(per_doc), "--kn-limit", str(kn_limit)]


def queue_run(cmd: list[str], source_type: str) -> None:
    """Queue an ingestion run and rerun so it executes at the top of the page.

    Running at the top (before the section selector) lets us switch the view to
    the Library on success without hitting Streamlit's widget-state rules.
    """
    st.session_state["pending_run"] = {"cmd": cmd, "source_type": source_type}
    st.rerun()


# Phase progression for the busy-overlay label. Higher rank = later phase, so the
# label only ever moves forward as markers stream in.
def _phase_from_line(line: str):
    """Map a streamed output line to a (rank, label) phase, or (0, None)."""
    low = line.lower()
    if "==> ingestion complete" in low or "==> elapsed" in low:
        return 5, "Finishing up..."
    m = re.search(r"==> knowledge doc (\d+)/(\d+)", low)
    if m:
        return 4, f"Generating training pairs ({m.group(1)}/{m.group(2)})..."
    if "==> generating knowledge" in low or "==> knowledge progress" in low or re.match(r"^\[\d+/\d+\]", line.strip()):
        return 4, "Generating training pairs..."
    if "==> enriched documents" in low or "==> enriching" in low:
        return 3, "Cleaning and enriching content..."
    if "==> raw documents" in low:
        return 2, "Collecting documents..."
    if "cloning" in low:
        return 1, "Cloning repository..."
    if "==> scraping" in low or "crawled" in low or "scrapy" in low:
        return 1, "Scraping the website..."
    if "==> extracting" in low:
        return 1, "Reading source..."
    return 0, None


def _fmt_duration(seconds) -> str:
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return ""
    if s <= 0:
        return ""
    if s < 60:
        return f"{s:0.1f}s"
    minutes, secs = divmod(int(round(s)), 60)
    return f"{minutes}m {secs}s"





status = auth.cli_status()
authed = status.get("authenticated", False)
if authed:
    st.success("Copilot CLI is authenticated. Ingestion connectors are unlocked.")
else:
    st.warning("Ingestion is LOCKED until the Copilot CLI is authenticated.")
    st.markdown(
        "This app runs inside WSL and checks the `copilot` CLI there (not the "
        "Windows copy).")

    st.markdown("**Step 1 - install the CLI** (one click, no sudo, runs in WSL):")
    if st.button("Install Copilot CLI now", key="install_copilot"):
        ph = st.empty()
        code, _ = R.run_and_stream(
            ["bash", "scripts/51_install_copilot.sh"], placeholder=ph)
        if code == 0:
            st.success("Install finished. Now do Step 2 (sign in) below.")
        else:
            st.error(f"Install failed (exit {code}). See the log above, or use "
                     "the manual commands below.")
    with st.expander("Manual install commands"):
        st.code(
            "curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -\n"
            "sudo apt-get install -y nodejs\n"
            "npm install -g @github/copilot",
            language="bash")

    st.markdown(
        "**Step 2 - sign in** (interactive, cannot be a button: it opens a "
        "device-code flow). In a WSL terminal run:")
    st.code("copilot        # then type /login and follow the device flow",
            language="bash")
    st.caption("When done, click Re-check and the connectors unlock.")
    with st.expander("Open embedded terminal (run copilot / login here)"):
        _term.render(key_prefix="term_ingestion")
    if st.button("Re-check login", key="ingestion_auth_recheck"):
        auth.cli_status(force=True)
        st.rerun()

SECTIONS = ["Website", "Local folder", "Archive", "Files (drag and drop)", "Git", "Coming soon", "Library"]
st.session_state.setdefault("ingest_nav", "Website")

# Execute a queued run at the very top (before the selector) so a successful run
# can switch the view to the Library. A blocking modal overlay is shown while the
# job streams, so the user cannot interact until it finishes.
_pending = st.session_state.pop("pending_run", None)
if _pending:
    _overlay = st.empty()
    _pstate = {"label": "Starting ingestion...", "rank": 0,
               "t0": time.perf_counter(), "last": 0.0}

    def _render_overlay():
        elapsed = time.perf_counter() - _pstate["t0"]
        ui.busy_overlay(
            _overlay, _pstate["label"],
            f"Elapsed {elapsed:0.1f}s. Please wait, do not close this tab.")

    def _on_line(line: str):
        rank, label = _phase_from_line(line)
        changed = False
        if label and rank >= _pstate["rank"]:
            if label != _pstate["label"]:
                changed = True
            _pstate["label"] = label
            _pstate["rank"] = rank
        now = time.perf_counter()
        if changed or (now - _pstate["last"]) >= 0.7:
            _pstate["last"] = now
            _render_overlay()

    _render_overlay()
    st.markdown("### Ingestion in progress")
    _log = st.empty()
    _code, _out = R.run_and_stream(_pending["cmd"], placeholder=_log, on_line=_on_line)
    _overlay.empty()
    _wall = time.perf_counter() - _pstate["t0"]
    _src = _pending["source_type"]
    if _code == 0:
        _latest = next((e for e in D.list_ingested() if e["source_type"] == _src), None)
        _dur = None
        if _latest:
            _dur = ((_latest.get("meta") or {}).get("timing") or {}).get("total_seconds")
        if _dur is None:
            _dur = round(_wall, 1)
        st.session_state["ingest_nav"] = "Library"
        st.session_state["ingest_last"] = {
            "ok": True,
            "source_type": _src,
            "slug": _latest["slug"] if _latest else None,
            "path": rel_path(_latest["path"]) if _latest else None,
            "duration": _dur,
        }
    else:
        _err_lines = [ln for ln in (_out or "").splitlines() if ln.strip().startswith("ERROR:")]
        _detail = _err_lines[-1].strip()[len("ERROR:"):].strip() if _err_lines else ""
        if _detail:
            st.error(f"Ingestion failed: {_detail}")
        else:
            st.error(f"Ingestion failed with exit {_code}. Check the log above and try again.")

section = st.radio("Source", SECTIONS, key="ingest_nav", horizontal=True)

if section == "Website":
    st.subheader("Website connector")
    _smart = st.session_state.pop("pending_smart", None)
    if _smart:
        try:
            from ingest import smart  # noqa: PLC0415
            with st.spinner("Analyzing the site with Copilot... this can take up to a minute."):
                _cfg = smart.suggest_website_config(
                    _smart, copilot_bin=auth.copilot_bin(), model="", timeout=180)
            st.session_state["web_max_pages"] = int(_cfg["max_pages"])
            st.session_state["web_depth"] = int(_cfg["depth"])
            st.session_state["web_follow"] = bool(_cfg["follow"])
            st.session_state["smart_reason"] = _cfg["reason"]
            st.session_state["smart_analysis"] = _cfg.get("analysis") or {}
            st.session_state.pop("smart_error", None)
            st.toast("Smart config applied.", icon="✨")
        except Exception as exc:  # noqa: BLE001
            st.session_state["smart_error"] = str(exc)
            st.session_state.pop("smart_reason", None)

    url = st.text_input("URL", placeholder="https://example.com/docs", key="web_url")
    if authed:
        if st.button("Smart config (analyze with Copilot)", key="web_smart",
                     help="Analyze the URL and let Copilot suggest max pages, depth, and follow."):
            if not url.strip():
                st.warning("Enter a URL first.")
            else:
                st.session_state["pending_smart"] = url.strip()
                st.rerun()
        if st.session_state.get("smart_reason"):
            _an = st.session_state.get("smart_analysis") or {}
            _applied = (f"max pages {st.session_state.get('web_max_pages')}, "
                        f"depth {st.session_state.get('web_depth')}, "
                        f"follow {st.session_state.get('web_follow')}")
            st.success(f"Smart config applied ({_applied}). {st.session_state['smart_reason']}")
            if _an.get("title") or _an.get("internal_links"):
                st.caption(f"Analyzed: {_an.get('title', '')[:80]} "
                           f"- {_an.get('internal_links', 0)} internal links found.")
        if st.session_state.get("smart_error"):
            st.warning(f"Smart config failed: {st.session_state['smart_error']}")
    c1, c2, c3 = st.columns(3)
    _mp_kw = {} if "web_max_pages" in st.session_state else {"value": 20}
    _dp_kw = {} if "web_depth" in st.session_state else {"value": 2}
    _fl_kw = {} if "web_follow" in st.session_state else {"value": True}
    max_pages = c1.number_input("Max pages", min_value=0, max_value=10000, step=1, key="web_max_pages", **_mp_kw)
    depth = c2.number_input("Depth", min_value=0, max_value=25, step=1, key="web_depth", **_dp_kw)
    follow = c3.checkbox("Follow links", key="web_follow", **_fl_kw)
    st.caption("Max pages = 0 means unlimited: it stops after 5 minutes. Re-run the "
               "same URL to continue with the pending pages (the library accumulates).")
    knowledge_args = knowledge_controls("web")
    if st.button("Run website ingestion", type="primary", key="web_run", disabled=not authed):
        if not url.strip():
            st.warning("Enter a URL first.")
        else:
            cmd = [
                D.PYTHON, "scripts/05_ingest.py", "--source", "website", "--url", url.strip(),
                "--max-pages", str(max_pages), "--depth", str(depth),
            ] + ([] if follow else ["--no-follow"]) + knowledge_args
            queue_run(cmd, "website")

if section == "Local folder":
    st.subheader("Local folder connector")
    folder_path = st.text_input("Folder path", placeholder="/mnt/c/path/to/docs", key="folder_path")
    st.caption("Windows paths like `C:\\Users\\me\\docs` are converted to WSL automatically.")
    knowledge_args = knowledge_controls("folder")
    if st.button("Run folder ingestion", type="primary", key="folder_run", disabled=not authed):
        if not folder_path.strip():
            st.warning("Enter a folder path first.")
        else:
            cmd = [D.PYTHON, "scripts/05_ingest.py", "--source", "folder", "--path", to_wsl_path(folder_path)] + knowledge_args
            queue_run(cmd, "folder")

if section == "Archive":
    st.subheader("Archive connector")
    archive_path = st.text_input("Archive path", placeholder="/mnt/c/path/to/archive.zip", key="archive_path")
    st.caption("Supports zip, tar, and 7z archives. Windows paths (`C:\\...`) are converted to WSL automatically.")
    knowledge_args = knowledge_controls("archive")
    if st.button("Run archive ingestion", type="primary", key="archive_run", disabled=not authed):
        if not archive_path.strip():
            st.warning("Enter an archive path first.")
        else:
            cmd = [D.PYTHON, "scripts/05_ingest.py", "--source", "archive", "--path", to_wsl_path(archive_path)] + knowledge_args
            queue_run(cmd, "archive")

if section == "Files (drag and drop)":
    st.subheader("Files connector")
    uploads = st.file_uploader("Upload files", accept_multiple_files=True, key="files_uploads")
    knowledge_args = knowledge_controls("files")
    if st.button("Run files ingestion", type="primary", key="files_run", disabled=not authed):
        if not uploads:
            st.warning("Upload at least one file first.")
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            upload_dir = D.INGEST / "_uploads" / stamp
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_paths = []
            for upload in uploads:
                safe_name = Path(upload.name).name
                target = upload_dir / safe_name
                target.write_bytes(upload.getbuffer())
                saved_paths.append(str(target))
            cmd = [D.PYTHON, "scripts/05_ingest.py", "--source", "files", "--files", *saved_paths] + knowledge_args
            queue_run(cmd, "files")

if section == "Git":
    st.subheader("Git connector")
    repo = st.text_input("Repository URL or local path", placeholder="https://github.com/org/repo", key="git_repo")
    branch = st.text_input("Branch", placeholder="Optional", key="git_branch")
    knowledge_args = knowledge_controls("git")
    if st.button("Run Git ingestion", type="primary", key="git_run", disabled=not authed):
        if not repo.strip():
            st.warning("Enter a repository URL or local path first.")
        else:
            cmd = [D.PYTHON, "scripts/05_ingest.py", "--source", "git", "--repo", to_wsl_path(repo)]
            if branch.strip():
                cmd += ["--branch", branch.strip()]
            cmd += knowledge_args
            queue_run(cmd, "git")

if section == "Coming soon":
    st.subheader("Coming soon connectors")
    connectors = [c for c in D.ingest_connectors() if c.get("coming_soon")]
    if not connectors:
        st.info("No coming soon connectors are registered.")
    else:
        for connector in connectors:
            name = connector.get("name") or connector.get("source") or "Connector"
            description = connector.get("description") or connector.get("label") or "Disabled for now."
            st.info(f"{name}: {description}")

if section == "Library":
    st.subheader("Ingestion library")
    _last = st.session_state.pop("ingest_last", None)
    if _last and _last.get("ok"):
        slug = _last.get("slug") or ""
        path = _last.get("path") or ""
        _durtxt = _fmt_duration(_last.get("duration"))
        st.success(f"Saved to library: {_last['source_type']} / {slug}"
                   + (f" -> `{path}`" if path else "")
                   + (f"  (took {_durtxt})" if _durtxt else ""))
        st.toast("Ingestion saved to the library.", icon="✅")
    entries = D.list_ingested()
    if not entries:
        st.info("No ingested runs yet.")
    else:
        st.dataframe(
            [{
                "source_type": e["source_type"],
                "slug": e["slug"],
                "documents": e["documents"],
                "alpaca": e["alpaca"],
                "size": e["size"],
                "time": _fmt_duration(((e.get("meta") or {}).get("timing") or {}).get("total_seconds")),
                "when": datetime.fromtimestamp(e["mtime"]).isoformat(timespec="seconds") if e["mtime"] else "",
            } for e in entries],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Manage runs**")
        for e in entries:
            key = f"{e['source_type']}/{e['slug']}"
            dur = _fmt_duration(((e.get("meta") or {}).get("timing") or {}).get("total_seconds"))
            desc = f"{e['source_type']} / {e['slug']}  -  {e['documents']} docs"
            if dur:
                desc += f", {dur}"
            confirm_key = f"confirm_del_{key}"
            rc1, rc2, rc3 = st.columns([5, 2, 2])
            rc1.write(desc)
            if st.session_state.get(confirm_key):
                if rc2.button("Confirm", key=f"cd_{key}", type="primary"):
                    ok = D.delete_ingested(e["path"])
                    st.session_state.pop(confirm_key, None)
                    if ok:
                        st.toast(f"Deleted {key}", icon="🗑️")
                    else:
                        st.session_state["delete_error"] = key
                    st.rerun()
                if rc3.button("Cancel", key=f"cx_{key}"):
                    st.session_state.pop(confirm_key, None)
                    st.rerun()
            else:
                if rc2.button("Delete", key=f"del_{key}"):
                    st.session_state[confirm_key] = True
                    st.rerun()
        if st.session_state.pop("delete_error", None):
            st.error("Could not delete the selected run.")

        labels = {f"{e['source_type']} / {e['slug']}": e for e in entries}
        picked = st.selectbox("Inspect a run", list(labels.keys()))
        entry = labels[picked]
        path = Path(entry["path"])
        st.caption(f"Path: `{rel_path(path)}`")
        meta = D.read_json(path / "meta.json") or entry.get("meta") or {}
        if meta:
            st.write("Metadata")
            st.json(meta)
        rows = D.read_jsonl_head(path / "documents.jsonl", 3)
        if rows:
            st.write("Document preview")
            st.json(rows)
        doc_path = path / "documents.jsonl"
        if doc_path.exists():
            st.download_button(
                "Download documents.jsonl",
                data=doc_path.read_bytes(),
                file_name=f"{entry['slug']}_documents.jsonl",
                mime="application/jsonl",
                key=f"download_{entry['source_type']}_{entry['slug']}",
            )
        if entry.get("has_alpaca"):
            st.caption(
                "To train on this source, open the Data page > From Ingestion "
                "and click Build training set (it merges selected sources into "
                "train.jsonl/val.jsonl, which is what training reads)."
            )
        else:
            st.caption(
                "No Alpaca pairs yet. Convert it on the Data page > From "
                "Ingestion (or re-ingest with knowledge enabled)."
            )

"""Merge QDoRA adapters and export the selected model to quantized ONNX."""
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "pages"
        else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))

import streamlit as st

from lib import discovery as D
from lib import runner as R
from lib import ui


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _rename_dir(path: Path, root: Path, new_name: str):
    """Rename a folder within `root`. Returns (ok, message)."""
    new_slug = _slug(new_name)
    if not new_slug:
        return False, "Enter a valid name."
    if new_slug == path.name:
        return False, "Name unchanged."
    target = root / new_slug
    if target.exists():
        return False, f"'{new_slug}' already exists."
    try:
        path.rename(target)
    except Exception as exc:  # noqa: BLE001
        return False, f"Rename failed: {exc}"
    return True, f"Renamed to `{new_slug}`."


def _delete_dir(path: Path, root: Path):
    """Delete a folder within `root`. Returns (ok, message)."""
    try:
        path = path.resolve()
        root = root.resolve()
        if root not in path.parents:
            return False, "Refusing to delete outside the target folder."
        if not path.exists():
            return False, "Folder no longer exists."
        shutil.rmtree(path)
    except Exception as exc:  # noqa: BLE001
        return False, f"Delete failed: {exc}"
    return True, f"Deleted `{path.name}`."


def _elapsed(job: dict) -> str:
    ts = (job or {}).get("started_at")
    if not ts:
        return ""
    try:
        secs = int((datetime.now() - datetime.fromisoformat(ts)).total_seconds())
    except Exception:  # noqa: BLE001
        return ""
    secs = max(secs, 0)
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"

st.set_page_config(page_title="Merge & Export", page_icon="🧩", layout="wide")
ui.page_loader()
st.title("🧩 Merge & Export")
st.caption("Fold the QDoRA adapter into a full model, then export the winner to "
           "quantized ONNX (INT4/INT8) for CPU inference on the Dev Box.")

merge_tab, export_tab, merged_tab, onnx_tab = st.tabs(
    ["Merge adapter", "Export to ONNX", "Merged models", "ONNX models"])

# --------------------------------------------------------------------------
with merge_tab:
    st.subheader("Merge adapter -> full model")
    st.caption("Wraps `scripts/20_merge_adapter.sh <tag>`. Runs on GPU; detached.")
    tag = st.selectbox("Model", D.TAGS,
                      format_func=lambda t: D.MODELS[t]["label"], key="merge_tag")
    m = D.MODELS[tag]

    # Discover trained runs (folders under saves/ holding a LoRA adapter),
    # so a custom-named run from the Train page can be merged too.
    runs = []
    if D.SAVES.exists():
        runs = [p for p in sorted(D.SAVES.iterdir())
                if (p / "adapter_config.json").exists()]
    if m["save"] not in runs and m["save"].exists():
        runs.insert(0, m["save"])
    if not runs:
        st.write(f"Adapter: `{m['save'].relative_to(D.REPO_ROOT)}` "
                 "❌ (train first)")
        adapter_path = m["save"]
        adapter_ok = False
    else:
        labels = {p.name: p for p in runs}
        default_idx = (list(labels).index(m["save"].name)
                       if m["save"].name in labels else 0)
        sel = st.selectbox("Adapter run to merge", list(labels),
                          index=default_idx, key="merge_run")
        adapter_path = labels[sel]
        adapter_ok = adapter_path.exists()
        st.write(f"Adapter: `{adapter_path.relative_to(D.REPO_ROOT)}` "
                 f"{'✅' if adapter_ok else '❌'}")
        with st.expander("Rename this adapter"):
            nn = st.text_input("New adapter name", value=adapter_path.name,
                              key=f"ren_ad_{adapter_path.name}")
            if st.button("Rename adapter", key=f"ren_ad_btn_{adapter_path.name}"):
                ok, msg = _rename_dir(adapter_path, D.SAVES, nn)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

    # Custom name for the merged full model. Default: adapter name + '-merge'.
    default_merge = f"{adapter_path.name}-merge"
    merge_name = st.text_input(
        "Merged model name", value=default_merge,
        key=f"merge_name_{tag}_{_slug(adapter_path.name)}",
        help="Folder under `merged/` for the full model. Prefilled with the "
             "adapter (model) name plus a '-merge' suffix.")
    merge_folder = _slug(merge_name) or _slug(default_merge)
    out_rel = f"merged/{merge_folder}"
    out_abs = D.REPO_ROOT / out_rel
    st.write(f"Output: `{out_rel}` "
             f"{'✅ ' + D.path_info(out_abs)['size'] if out_abs.exists() else '(none yet)'}")

    job_name = f"merge_{tag}"
    job = R.load_jobs().get(job_name)
    status = R.job_status(job)
    if st.button("▶ Merge", type="primary",
                 disabled=(status == "running" or not adapter_ok),
                 key="merge_btn"):
        job = R.launch_detached(
            job_name, ["bash", "scripts/20_merge_adapter.sh", tag,
                       str(adapter_path.relative_to(D.REPO_ROOT)), out_rel])
        st.success(f"Launched (pid {job['pid']}). Merging to {out_rel}.")
        status = "running"
    if job:
        el = _elapsed(job)
        st.caption(f"Status: **{status}**" + (f"  |  elapsed {el}" if el else ""))
        if status == "running":
            prog = R.progress_from_log(job["log"])
            if prog:
                st.progress(prog[0], text=prog[1])
            else:
                st.progress(0.0, text="Loading base model and merging...")
        elif status == "done":
            st.progress(1.0, text="Done")
        elif status == "failed":
            code = R.job_exit_code(job)
            st.error(f"Merge failed (exit code {code}). See the log below.")
        elif status == "unknown":
            st.error("The merge process ended abruptly without an exit code, "
                     "likely killed by the OOM killer while loading the full "
                     "base model. Check the WSL memory cap in .wslconfig and "
                     "retry. Log below.")
        st.code(R.tail(job["log"], 250) or "(no output yet)", language="text")
    if status == "running":
        time.sleep(3)
        st.rerun()

# --------------------------------------------------------------------------
with export_tab:
    st.subheader("Export merged model -> quantized ONNX (INT4/INT8)")
    st.caption("Wraps `scripts/40_export_onnx.sh <src> <dst>` "
               "(onnxruntime-genai model builder, CPU-optimized).")

    # List merged full models (folders under merged/ with a config.json).
    merged_dirs = []
    if D.MERGED.exists():
        merged_dirs = [p for p in sorted(D.MERGED.iterdir())
                       if p.is_dir() and (p / "config.json").exists()]
    if not merged_dirs:
        st.info("No merged models yet. Merge an adapter first (Merge tab).")
        src = st.text_input("Merged source dir", value="merged/")
    else:
        mlabels = {p.name: p for p in merged_dirs}
        msel = st.selectbox("Merged model to export", list(mlabels),
                           key="exp_src")
        src = str(mlabels[msel].relative_to(D.REPO_ROOT))

    dst = st.text_input("ONNX output dir",
                       value=f"onnx/{Path(src).name}",
                       key=f"exp_dst_{_slug(Path(src).name)}")
    merged_ok = (D.REPO_ROOT / src).exists()
    st.write(f"Source {'✅' if merged_ok else '❌ (merge first)'}  |  "
             f"Output {'✅ ' + D.path_info(D.REPO_ROOT / dst)['size'] if (D.REPO_ROOT / dst).exists() else '(none yet)'}")

    ejob_name = f"export_{_slug(Path(src).name) or 'model'}"
    ejob = R.load_jobs().get(ejob_name)
    estatus = R.job_status(ejob)
    if st.button("▶ Export ONNX", type="primary",
                 disabled=(estatus == "running" or not merged_ok),
                 key="exp_btn"):
        ejob = R.launch_detached(
            ejob_name, ["bash", "scripts/40_export_onnx.sh", src, dst])
        st.success(f"Launched (pid {ejob['pid']}).")
        estatus = "running"
    if estatus == "running" and st.button("⏹ Stop export", key="exp_stop"):
        if R.stop_job(ejob_name):
            st.warning("Export stopped. Partial ONNX output (if any) may be "
                       "incomplete; delete it from the ONNX models tab.")
        else:
            st.error("Could not stop the export job.")
        time.sleep(1)
        st.rerun()
    if ejob:
        el = _elapsed(ejob)
        st.caption(f"Status: **{estatus}**" + (f"  |  elapsed {el}" if el else ""))
        prog = R.progress_from_log(ejob["log"])
        if estatus == "running":
            if prog and prog[0] >= 0.999:
                st.progress(0.9, text=f"{prog[1]} done - tracing / finalizing "
                                      "(no % available)")
            elif prog:
                st.progress(prog[0], text=prog[1])
            else:
                st.progress(0.0, text="Working (tracing / loading)...")
            st.info("ONNX export of a multi-billion-parameter model is heavy: the "
                    "tracing phase can run for many minutes with no new log "
                    "lines, and it writes multi-GB files. This is normal, not a "
                    "freeze. The job runs detached, so you can leave this page "
                    "and come back later.")
        elif estatus == "done":
            st.progress(1.0, text="Done")
        elif estatus == "failed":
            code = R.job_exit_code(ejob)
            st.error(f"Export failed (exit code {code}). See the log below for "
                     "the traceback.")
        elif estatus == "unknown":
            st.error("The export process ended abruptly without an exit code. "
                     "The most likely cause is the Linux OOM killer running out "
                     "of memory during the heavy FP32 tracing phase (an 8B model "
                     "needs ~35GB). Check the WSL memory cap in .wslconfig "
                     "(memory>=48GB) and retry. Log below.")
        st.code(R.tail(ejob["log"], 250) or "(no output yet)", language="text")
        if st.button("🔄 Refresh", key="exp_refresh"):
            st.rerun()
    if estatus == "running":
        time.sleep(5)
        st.rerun()

# --------------------------------------------------------------------------
with merged_tab:
    st.subheader("Merged full models")
    st.caption("Full models produced by the Merge tab, stored under `merged/`.")

    merged_dirs = []
    if D.MERGED.exists():
        merged_dirs = [p for p in sorted(D.MERGED.iterdir())
                       if p.is_dir() and (p / "config.json").exists()]
    if not merged_dirs:
        st.info("No merged models yet. Use the Merge tab to create one.")
    else:
        st.dataframe(
            [{
                "model": p.name,
                "size": D.path_info(p)["size"],
                "exported": "✅" if (D.ONNX / p.name).exists() else "-",
                "path": str(p.relative_to(D.REPO_ROOT)),
            } for p in merged_dirs],
            use_container_width=True, hide_index=True)
        st.caption(f"{len(merged_dirs)} merged model(s). Select one in the "
                   "Export to ONNX tab to export it.")

        with st.expander("Rename a merged model"):
            mnames = {p.name: p for p in merged_dirs}
            rsel = st.selectbox("Merged model", list(mnames), key="ren_mg_sel")
            nn = st.text_input("New name", value=rsel, key=f"ren_mg_{rsel}")
            if st.button("Rename merged model", key="ren_mg_btn"):
                ok, msg = _rename_dir(mnames[rsel], D.MERGED, nn)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

        with st.expander("🗑 Delete a merged model"):
            dnames = {p.name: p for p in merged_dirs}
            dsel = st.selectbox("Merged model to delete", list(dnames),
                                key="del_mg_sel")
            st.caption(f"Frees {D.path_info(dnames[dsel])['size']}. This cannot "
                       "be undone.")
            confirm = st.checkbox("Yes, delete this merged model permanently",
                                  key=f"del_mg_ok_{dsel}")
            if st.button("Delete merged model", key="del_mg_btn",
                         disabled=not confirm):
                ok, msg = _delete_dir(dnames[dsel], D.MERGED)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

# --------------------------------------------------------------------------
with onnx_tab:
    st.subheader("Exported ONNX models")
    st.caption("Final quantized models (INT4 weights + INT8 compute) ready for "
               "CPU inference on the Dev Box, stored under `onnx/`. Ship the "
               "whole folder.")

    onnx_dirs = D.list_onnx_models()
    if not onnx_dirs:
        st.info("No ONNX models yet. Use the Export to ONNX tab to create one.")
    else:
        st.dataframe(
            [{
                "model": p.name,
                "size": D.path_info(p)["size"],
                "quant": "INT4/INT8",
                "files": sum(1 for _ in p.glob("*.onnx")),
                "path": str(p.relative_to(D.REPO_ROOT)),
            } for p in onnx_dirs],
            use_container_width=True, hide_index=True)
        st.caption(f"{len(onnx_dirs)} ONNX model(s) ready for deployment.")

        with st.expander("Rename an ONNX model"):
            onames = {p.name: p for p in onnx_dirs}
            osel = st.selectbox("ONNX model", list(onames), key="ren_onnx_sel")
            onn = st.text_input("New name", value=osel, key=f"ren_onnx_{osel}")
            if st.button("Rename ONNX model", key="ren_onnx_btn"):
                ok, msg = _rename_dir(onames[osel], D.ONNX, onn)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

        with st.expander("🗑 Delete an ONNX model"):
            odnames = {p.name: p for p in onnx_dirs}
            odsel = st.selectbox("ONNX model to delete", list(odnames),
                                 key="del_onnx_sel")
            st.caption(f"Frees {D.path_info(odnames[odsel])['size']}. This cannot "
                       "be undone.")
            oconfirm = st.checkbox("Yes, delete this ONNX model permanently",
                                   key=f"del_onnx_ok_{odsel}")
            if st.button("Delete ONNX model", key="del_onnx_btn",
                         disabled=not oconfirm):
                ok, msg = _delete_dir(odnames[odsel], D.ONNX)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

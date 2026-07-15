"""Data preparation: generate synthetic data, convert raw -> Alpaca, validate."""
import sys
import time
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "pages"
        else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))

import streamlit as st

from lib import discovery as D
from lib import runner as R
from lib import ui

st.set_page_config(page_title="Data", page_icon="📦", layout="wide")
ui.page_loader()
st.title("📦 Data preparation")
st.caption("Build the Alpaca-format JSONL that both models train on. Files land "
           "in `data/processed/`.")

tab_ingest, tab_view, tab_gen, tab_conv, tab_val = st.tabs(
    ["From Ingestion", "Alpaca viewer", "Generate synthetic",
     "Convert raw -> Alpaca", "Validate"])

# --------------------------------------------------------------------------
with tab_ingest:
    st.subheader("Build train/val from ingested sources")
    st.caption("Combine your ingested sources into `data/processed/train.jsonl` "
               "and `val.jsonl` (what training actually reads). Sources without "
               "knowledge pairs are converted to Alpaca automatically.")

    entries = D.list_ingested()
    if not entries:
        st.info("No ingested sources yet. Use the Ingestion page first, then "
                "come back here to build the training set.")
    else:
        st.markdown("**Sources**")
        selected: list[str] = []
        for e in entries:
            key = f"{e['source_type']}/{e['slug']}"
            cols = st.columns([0.4, 3.0, 1.1, 1.6, 1.4])
            checked = cols[0].checkbox(" ", value=True, key=f"ts_pick_{key}",
                                       label_visibility="collapsed")
            cols[1].markdown(f"`{key}`")
            cols[2].caption(f"{e['documents']} docs")
            if e["has_alpaca"]:
                cols[3].caption(f"converted ({e['alpaca']} pairs)")
            else:
                cols[3].caption("not converted")
            btn_label = "Re-convert" if e["has_alpaca"] else "Convert"
            if cols[4].button(btn_label, key=f"ts_conv_{key}"):
                cmd = [D.PYTHON, "scripts/06_convert_ingested.py",
                       "--source-type", e["source_type"], "--slug", e["slug"],
                       "--per-doc", str(st.session_state.get("ts_perdoc", 3))]
                if e["has_alpaca"]:
                    cmd.append("--force")
                jn = f"convert_{e['source_type']}_{e['slug']}"
                R.launch_detached(jn, cmd, env=R.build_env())
                st.session_state["ts_active_job"] = jn
                st.rerun()
            if checked:
                selected.append(key)
            if e["has_alpaca"]:
                with st.expander(f"Preview pairs - {key}"):
                    for j, r in enumerate(
                            D.read_jsonl_head(e["path"] / "alpaca.jsonl", 3), 1):
                        st.markdown(f"**#{j} instruction:** "
                                    f"{str(r.get('instruction',''))[:200]}")
                        if r.get("input"):
                            st.caption(f"input: {str(r.get('input'))[:200]}")
                        st.caption(f"output: {str(r.get('output',''))[:300]}")
                    st.caption("Full browsing in the Alpaca viewer tab.")

        st.divider()
        c1, c2, c3 = st.columns(3)
        val_ratio = c1.number_input("Val ratio", min_value=0.0, max_value=0.9,
                                    value=0.1, step=0.05, key="ts_val")
        per_doc = c2.number_input("Pairs per doc (convert)", min_value=1,
                                 max_value=10, value=3, step=1, key="ts_perdoc")
        include_syn = c3.checkbox("Include current train.jsonl", value=False,
                                 key="ts_syn")
        auto_convert = st.checkbox(
            "Auto-convert selected sources that lack Alpaca (uses Copilot)",
            value=True, key="ts_auto")
        force_convert = st.checkbox(
            "Force re-convert (regenerate pairs even if they already exist)",
            value=False, key="ts_force")

        build_job = "build_dataset"
        build = st.button("🧱 Build training set", type="primary",
                         disabled=not selected)
        if build:
            cmd = [D.PYTHON, "scripts/07_build_training_set.py",
                   "--val-ratio", str(val_ratio), "--per-doc", str(per_doc)]
            for s in selected:
                cmd += ["--source", s]
            if auto_convert:
                cmd.append("--auto-convert")
            if force_convert:
                cmd.append("--force-convert")
            if include_syn:
                cmd += ["--include-synthetic", "data/processed/train.jsonl"]
            job = R.launch_detached(build_job, cmd, env=R.build_env())
            st.session_state["ts_active_job"] = build_job
            st.success(f"Building (pid {job['pid']}). Logs below.")
            st.rerun()

        active = st.session_state.get("ts_active_job")
        if active:
            jobs = R.load_jobs()
            job = jobs.get(active)
            status = R.job_status(job)
            st.caption(f"Job `{active}` status: **{status}**")
            if job:
                st.code(R.tail(job["log"], 200) or "(no output yet)",
                        language="text")
            if status == "done" and active == build_job:
                if D.TRAIN_JSONL.exists():
                    st.success(
                        f"Ready to train: {D.count_lines(D.TRAIN_JSONL)} train "
                        f"/ {D.count_lines(D.VAL_JSONL)} val rows in "
                        "`data/processed/`.")
            if status == "running":
                time.sleep(3)
                st.rerun()

# --------------------------------------------------------------------------
with tab_view:
    st.subheader("Alpaca pairs viewer")
    st.caption("Browse the stored Alpaca pairs from processed data and each "
               "ingested source.")

    opts: dict = {}
    if D.TRAIN_JSONL.exists():
        opts[f"processed / train.jsonl ({D.count_lines(D.TRAIN_JSONL)} pairs)"] = \
            D.TRAIN_JSONL
    if D.VAL_JSONL.exists():
        opts[f"processed / val.jsonl ({D.count_lines(D.VAL_JSONL)} pairs)"] = \
            D.VAL_JSONL
    for e in D.list_ingested():
        if e["has_alpaca"]:
            opts[f"ingest / {e['source_type']}/{e['slug']} "
                 f"({e['alpaca']} pairs)"] = e["path"] / "alpaca.jsonl"

    if not opts:
        st.info("No Alpaca files stored yet. Build a training set below, or "
                "ingest a source with knowledge generation enabled.")
    else:
        label = st.selectbox("Alpaca file", list(opts), key="av_file")
        path = opts[label]
        total = D.count_lines(path)
        cva, cvb = st.columns(2)
        page_size = int(cva.number_input("Per page", min_value=1, max_value=100,
                                        value=10, step=5, key="av_size"))
        max_page = max(1, (total + page_size - 1) // page_size)
        page = int(cvb.number_input("Page", min_value=1, max_value=max_page,
                                   value=1, step=1, key="av_page"))
        start = (page - 1) * page_size
        rows = D.read_jsonl_head(path, start + page_size)[start:start + page_size]
        st.caption(f"Showing {min(start + 1, total)}-"
                   f"{min(start + page_size, total)} of {total}")
        for i, r in enumerate(rows, start=start + 1):
            head = str(r.get("instruction", "")).strip().replace("\n", " ")[:80]
            with st.expander(f"#{i}  {head or '(empty)'}"):
                st.markdown("**Instruction**")
                st.write(r.get("instruction", ""))
                if r.get("input"):
                    st.markdown("**Input**")
                    st.write(r.get("input"))
                st.markdown("**Output**")
                st.write(r.get("output", ""))

# --------------------------------------------------------------------------
with tab_gen:
    st.subheader("Generate a synthetic Alpaca dataset")
    st.caption("Wraps `scripts/01_generate_sample_data.py` for quick smoke / "
               "demo data.")
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("Examples (--n)", min_value=8, max_value=100000,
                        value=2000, step=100)
    out = c2.text_input("Output (--out)", value="data/processed/train.jsonl")
    seed = c3.number_input("Seed (--seed)", value=42, step=1)
    if st.button("Generate", type="primary", key="gen"):
        ph = st.empty()
        code, _ = R.run_and_stream(
            [D.PYTHON, "scripts/01_generate_sample_data.py",
             "--n", str(n), "--out", out, "--seed", str(seed)],
            placeholder=ph)
        (st.success if code == 0 else st.error)(
            f"Exit {code}. Wrote {out}" if code == 0 else f"Failed (exit {code}).")
        rows = D.read_jsonl_head(D.REPO_ROOT / out, 3)
        if rows:
            st.write("Preview:")
            st.json(rows)

# --------------------------------------------------------------------------
with tab_conv:
    st.subheader("Convert your own raw JSON/JSONL to Alpaca")
    st.caption("Wraps `scripts/02_convert_to_alpaca.py`. Drop your file in "
               "`data/raw/` first. Produces train.jsonl + val.jsonl.")
    inp = st.text_input("Input file (--in)", value="data/raw/mydata.jsonl")
    c1, c2, c3 = st.columns(3)
    ik = c1.text_input("instruction key", value="instruction")
    xk = c2.text_input("input key", value="input")
    ok = c3.text_input("output key", value="output")
    c4, c5 = st.columns(2)
    val_ratio = c4.number_input("val ratio", min_value=0.0, max_value=0.9,
                               value=0.1, step=0.05)
    out_dir = c5.text_input("out dir (--out-dir)", value="data/processed")
    if st.button("Convert", type="primary", key="conv"):
        ph = st.empty()
        code, _ = R.run_and_stream(
            [D.PYTHON, "scripts/02_convert_to_alpaca.py", "--in", inp,
             "--out-dir", out_dir, "--instruction-key", ik, "--input-key", xk,
             "--output-key", ok, "--val-ratio", str(val_ratio)],
            placeholder=ph)
        (st.success if code == 0 else st.error)(f"Exit {code}.")

# --------------------------------------------------------------------------
with tab_val:
    st.subheader("Validate an Alpaca JSONL")
    st.caption("Wraps `scripts/03_validate_data.py` (schema + basic quality).")
    vin = st.text_input("File to validate (--in)",
                       value="data/processed/train.jsonl")
    if st.button("Validate", type="primary", key="val"):
        ph = st.empty()
        code, _ = R.run_and_stream(
            [D.PYTHON, "scripts/03_validate_data.py", "--in", vin],
            placeholder=ph)
        (st.success if code == 0 else st.error)(
            "Looks valid." if code == 0 else f"Validation issues (exit {code}).")
    p = D.REPO_ROOT / vin
    if p.exists():
        st.caption(f"{D.count_lines(p)} rows - {D.path_info(p)['size']}")

"""Training: launch QDoRA fine-tuning as a detached job with live logs."""
import re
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
from lib import traincfg as T
from lib import ui

st.set_page_config(page_title="Train", page_icon="🚀", layout="wide")
ui.page_loader()
st.title("🚀 QDoRA training")
st.caption("Fine-tune a model with the same QDoRA recipe. Long jobs run detached "
           "so they survive page reruns; logs stream below.")

# ---- GPU status -----------------------------------------------------------
gpu = D.gpu_info()
with st.expander("GPU status", expanded=True):
    if gpu.get("available"):
        st.success(gpu.get("summary", "CUDA available"))
    else:
        st.warning(gpu.get("summary", "No CUDA GPU detected - training needs the "
                                      "RTX 5090."))

# ---- pick model -----------------------------------------------------------
tag = st.selectbox("Model", D.TAGS,
                  format_func=lambda t: D.MODELS[t]["label"])
m = D.MODELS[tag]
c1, c2, c3 = st.columns(3)
c1.metric("Base", m["base"])
c2.metric("Params", m["params"])
c3.metric("License", m["license"])

# ---- training data --------------------------------------------------------
st.subheader("Training data")
n_train = D.count_lines(D.TRAIN_JSONL) if D.TRAIN_JSONL.exists() else 0
n_val = D.count_lines(D.VAL_JSONL) if D.VAL_JSONL.exists() else 0
st.caption(
    f"Training reads `data/processed/train.jsonl` "
    f"(**{n_train}** rows) and `val.jsonl` (**{n_val}** rows). "
    "Pick which ingested sources feed it, then rebuild.")
st.warning(
    f"The current `train.jsonl` ({n_train} rows) is a small **test / mockup** "
    "sample. For real training, rebuild from your ingested sources below.")

entries = D.list_ingested()
scope = st.radio(
    "Data scope", ["Individual source", "All ingested sources",
                   "Keep current train.jsonl (test mockup)"],
    horizontal=True, key="td_scope",
    help="'Individual' trains on one ingested source. 'All' merges every "
         "ingested source. 'Keep current' uses the small test mockup already "
         "in train.jsonl.")

pick = None
if scope == "Individual source":
    if not entries:
        st.info("No ingested sources yet. Use the Ingestion page first.")
    else:
        labels = {f"{e['source_type']}/{e['slug']}":
                  (f"{e['source_type']}/{e['slug']} - {e['documents']} docs, "
                   + (f"{e['alpaca']} pairs" if e["has_alpaca"]
                      else "not converted"))
                  for e in entries}
        pick = st.selectbox("Source", list(labels), format_func=labels.get,
                            key="td_pick")
elif scope == "All ingested sources" and not entries:
    st.info("No ingested sources yet. Use the Ingestion page first.")

if scope != "Keep current train.jsonl (test mockup)":
    cda, cdb, cdc = st.columns(3)
    td_val = cda.number_input("Val ratio", min_value=0.0, max_value=0.9,
                             value=0.1, step=0.05, key="td_val",
                             help="Fraction held out into val.jsonl.")
    td_perdoc = cdb.number_input("Pairs per doc", min_value=1, max_value=10,
                                value=3, step=1, key="td_perdoc",
                                help="Q&A pairs generated per document when "
                                     "converting a source that lacks Alpaca.")
    td_auto = cdc.checkbox("Auto-convert missing Alpaca", value=True,
                          key="td_auto",
                          help="Convert selected sources to Alpaca (uses "
                               "Copilot) if they have no pairs yet.")
    td_force = st.checkbox(
        "Force re-convert (regenerate pairs even if they already exist)",
        value=False, key="td_force",
        help="Re-run Alpaca generation for the selected sources instead of "
             "reusing their stored pairs.")
    disabled = (scope == "All ingested sources" and not entries) or (
        scope == "Individual source" and pick is None)
    if st.button("🧱 Rebuild training set", key="td_build", disabled=disabled):
        cmd = [D.PYTHON, "scripts/07_build_training_set.py",
               "--val-ratio", str(td_val), "--per-doc", str(td_perdoc)]
        if scope == "All ingested sources":
            cmd.append("--all")
        else:
            cmd += ["--source", pick]
        if td_auto:
            cmd.append("--auto-convert")
        if td_force:
            cmd.append("--force-convert")
        job = R.launch_detached("build_dataset", cmd, env=R.build_env())
        st.session_state["td_job"] = "build_dataset"
        st.success(f"Building (pid {job['pid']}). Logs below.")
        st.rerun()

td_active = st.session_state.get("td_job")
if td_active:
    tj = R.load_jobs().get(td_active)
    tstatus = R.job_status(tj)
    st.caption(f"Build job status: **{tstatus}**")
    if tj:
        st.code(R.tail(tj["log"], 200) or "(no output yet)", language="text")
    if tstatus == "running":
        time.sleep(3)
        st.rerun()

# ---- config editor --------------------------------------------------------
cfg_path = m["config"]
st.subheader("Training config")
st.caption(f"`{cfg_path.relative_to(D.REPO_ROOT)}` - adjust the options (hover "
           "the ? for help) and save before launch.")

if not cfg_path.exists():
    st.error(f"Config not found at {cfg_path}")
else:
    cfg = T.load(cfg_path)

    # Fixed/managed fields (set by the model registry + pipeline).
    ro = " | ".join(
        f"{k}: {cfg[k]}" for k in T.READONLY_KEYS if k in cfg)
    if ro:
        st.caption(f"Fixed for this model: {ro}")

    # Structured form: one widget per changing option, each with a tooltip.
    new_vals: dict = {}
    for group in T.FIELDS:
        present = [f for f in group["fields"] if f["key"] in cfg]
        if not present:
            continue
        st.markdown(f"**{group['group']}**")
        cols = st.columns(3)
        for i, field in enumerate(present):
            key = field["key"]
            col = cols[i % 3]
            wkey = f"cfg_{tag}_{key}"
            cur = cfg[key]
            kind = field["kind"]
            if kind == "bool":
                new_vals[key] = col.checkbox(
                    field["label"], value=bool(cur), help=field["help"],
                    key=wkey)
            elif kind == "select":
                choices = list(field["choices"])
                if cur not in choices:
                    choices = [cur, *choices]
                new_vals[key] = col.selectbox(
                    field["label"], choices, index=choices.index(cur),
                    help=field["help"], key=wkey)
            elif kind == "int":
                new_vals[key] = int(col.number_input(
                    field["label"], value=int(cur),
                    min_value=int(field.get("min", 0)),
                    max_value=int(field.get("max", 2147483647)),
                    step=int(field.get("step", 1)), help=field["help"],
                    key=wkey))
            else:  # float
                new_vals[key] = float(col.number_input(
                    field["label"], value=float(cur),
                    min_value=float(field.get("min", 0.0)),
                    max_value=float(field.get("max", 1e9)),
                    step=float(field.get("step", 0.01)),
                    format=field.get("format", "%.4f"), help=field["help"],
                    key=wkey))

    # Live estimate from the current (unsaved) widget values.
    preview = {**cfg, **new_vals}
    n_train = D.count_lines(D.TRAIN_JSONL) if D.TRAIN_JSONL.exists() else 0
    eff = T.effective_batch(preview)
    steps = T.estimated_steps(preview, n_train)
    st.info(f"Effective batch size: **{eff}** "
            f"(bsz {preview.get('per_device_train_batch_size')} x accum "
            f"{preview.get('gradient_accumulation_steps')}). "
            + (f"~**{steps}** optimizer steps over "
               f"{preview.get('num_train_epochs')} epoch(s) on {n_train} train "
               "rows." if n_train else
               "Build a training set on the Data page to estimate total steps."))

    if st.button("💾 Save config", type="primary"):
        cfg.update(new_vals)
        T.save(cfg_path, cfg)
        st.success("Saved.")

    with st.expander("Advanced (raw YAML)"):
        text = cfg_path.read_text(encoding="utf-8")
        edited = st.text_area("YAML", value=text, height=320, key=f"raw_{tag}")
        if st.button("Save raw YAML", key=f"saveraw_{tag}"):
            cfg_path.write_text(edited, encoding="utf-8")
            st.success("Saved raw YAML.")

# ---- token + launch -------------------------------------------------------
st.subheader("Launch")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


# Default run name = model save base + current training-data descriptor.
save_base = m["save"].name
_scope = st.session_state.get("td_scope", "")
if _scope == "Individual source" and st.session_state.get("td_pick"):
    _ts_tok = _slug(st.session_state["td_pick"])
elif _scope == "All ingested sources":
    _ts_tok = "all"
else:
    _ts_tok = "mock"
default_run = f"{save_base}-{_ts_tok}" if _ts_tok else save_base

run_name = st.text_input(
    "Trained model name", value=default_run, key=f"run_name_{tag}",
    help="Folder under `saves/` where the trained adapter is written. "
         "Prefilled with the model name plus the current training data.")
run_folder = _slug(run_name) or default_run
out_rel = f"saves/{run_folder}"
st.caption(f"Adapter will be saved to `{out_rel}`.")

hf_token = st.text_input("HF_TOKEN (needed to download gated bases)",
                        type="password")
job_name = f"train_{tag}"
jobs = R.load_jobs()
job = jobs.get(job_name)
status = R.job_status(job)

col_a, col_b = st.columns(2)
launch = col_a.button("▶ Start training", type="primary",
                      disabled=(status == "running"))
stop = col_b.button("⏹ Stop", disabled=(status != "running"))

if launch:
    # Persist the chosen output folder into the config the trainer reads.
    cfg_launch = T.load(cfg_path)
    cfg_launch["output_dir"] = out_rel
    T.save(cfg_path, cfg_launch)
    st.session_state[f"run_out_{tag}"] = out_rel
    env = R.build_env({"HF_TOKEN": hf_token or None,
                       "HUGGING_FACE_HUB_TOKEN": hf_token or None})
    job = R.launch_detached(
        job_name, ["bash", str(m["train_script"].relative_to(D.REPO_ROOT))],
        env=env)
    st.success(f"Launched (pid {job['pid']}). Saving to {out_rel}. Logs below.")
    status = "running"

if stop:
    R.stop_job(job_name)
    st.warning("Stop signal sent.")
    status = R.job_status(R.load_jobs().get(job_name))

# ---- live logs + loss -----------------------------------------------------
st.subheader("Logs")
st.caption(f"Status: **{status}**")
if job:
    st.code(R.tail(job["log"], 300) or "(no output yet)", language="text")

    # training loss from trainer_log.jsonl in the active output folder
    _out = st.session_state.get(f"run_out_{tag}") or cfg.get("output_dir")
    save_dir = (D.REPO_ROOT / _out) if _out else m["save"]
    tlog = save_dir / "trainer_log.jsonl"
    rows = D.read_jsonl_head(tlog, 100000) if tlog.exists() else []
    losses = [(r.get("current_steps") or r.get("step"), r.get("loss"))
              for r in rows if r.get("loss") is not None]
    if losses:
        st.line_chart({"loss": [v for _, v in losses]})
else:
    st.info("No training job started yet for this model.")

if status == "running":
    time.sleep(3)
    st.rerun()

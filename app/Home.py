"""QDoRA Pipeline - Home dashboard.

Run with:  bash scripts/50_serve_app.sh   (then open http://localhost:8501)
"""
import sys
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "pages"
        else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))

import streamlit as st

from lib import discovery as D
from lib import ui

st.set_page_config(page_title="QDoRA Pipeline", page_icon="🧠", layout="wide")
ui.page_loader()

st.title("🧠 QDoRA Fine-Tune & Compare")
st.caption("Qwen3-8B vs Phi-4  -  train with QDoRA, compare on agent-quality "
           "metrics, pick a winner, export INT8 ONNX for CPU. Use the pages in "
           "the left sidebar to drive the whole pipeline.")

# --------------------------------------------------------------------------
# Environment / GPU
# --------------------------------------------------------------------------
st.header("Environment")
col1, col2 = st.columns(2)

with col1:
    st.subheader("GPU")
    info = D.gpu_info()
    if info["gpus"]:
        for g in info["gpus"]:
            st.metric(
                g["name"],
                f"{g['mem_used_mb']} / {g['mem_total_mb']} MB",
                f"{g['util_pct']}% util")
    elif info["nvidia_smi"] is None:
        st.warning("nvidia-smi not found (no GPU visible in this environment).")
    else:
        st.info("GPU present but no rows parsed.")

with col2:
    st.subheader("PyTorch / CUDA")
    t = info.get("torch")
    if t:
        st.write(f"**torch** {t['version']}")
        if t["cuda_available"]:
            st.success(f"CUDA available - {t['device']} (sm_{t['capability']})")
        else:
            st.warning("CUDA not available to torch.")
    else:
        st.info("torch not importable in this env.")
    st.caption(f"venv python: `{D.PYTHON}`")

# --------------------------------------------------------------------------
# Artifact status
# --------------------------------------------------------------------------
st.header("Pipeline status")


def badge(ok: bool) -> str:
    return "✅" if ok else "⬜"


status = D.artifact_status()

st.subheader("Data")
d = status["data"]
c1, c2 = st.columns(2)
c1.write(f"{badge(d['train']['exists'])} **train.jsonl** - "
         f"{d['train']['rows']} rows ({d['train']['size']})")
c2.write(f"{badge(d['val']['exists'])} **val.jsonl** - "
         f"{d['val']['rows']} rows ({d['val']['size']})")

st.subheader("Models")
rows = []
for tag, m in status["models"].items():
    rows.append({
        "model": D.MODELS[tag]["label"],
        "adapter": f"{badge(m['adapter']['exists'])} {m['adapter']['size']}",
        "merged": f"{badge(m['merged']['exists'])} {m['merged']['size']}",
        "onnx": f"{badge(m['onnx']['exists'])} {m['onnx']['size']}",
        "metrics": badge(m["metrics"]["exists"]),
        "scored": badge(m["scored"]["exists"]),
    })
st.dataframe(rows, use_container_width=True, hide_index=True)

st.subheader("Comparison")
r = status["reports"]
c1, c2, c3 = st.columns(3)
c1.write(f"{badge(r['judge']['exists'])} judge_results.json")
c2.write(f"{badge(r['pdf']['exists'])} comparison_report.pdf")
c3.write(f"{badge(r['markdown']['exists'])} report.md")

st.divider()
st.markdown(
    "**Suggested flow:** `1 Data` -> `2 Train` -> `3 Merge & Export` -> "
    "`4 Evaluate & Judge` -> `5 Reports` (generate + store + view the PDF) -> "
    "`6 Inference`.")
if st.button("🔄 Refresh status"):
    st.rerun()

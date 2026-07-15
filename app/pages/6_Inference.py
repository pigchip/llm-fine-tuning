"""Inference: chat with an exported quantized ONNX model via the SDK (CPU)."""
import sys
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "pages"
        else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))

import streamlit as st

from lib import discovery as D
from lib import ui

st.set_page_config(page_title="Inference", page_icon="💬", layout="wide")
ui.page_loader()
st.title("💬 Inference (ONNX, CPU)")
st.caption("Chat with an exported quantized ONNX model using "
           "`sdk/inference.py` - the same onnxruntime-genai runtime the Dev "
           "Box uses.")

onnx_models = D.list_onnx_models()
if not onnx_models:
    st.info("No ONNX models exported yet. Use **Merge & Export** first.")
    st.stop()

# ---- model + generation controls -----------------------------------------
with st.sidebar:
    st.header("Model")
    choice = st.selectbox("ONNX model dir", onnx_models,
                         format_func=lambda p: p.name)
    threads = st.number_input("CPU threads (0 = auto)", 0, 64, 0)
    system_prompt = st.text_area("System prompt", value="")
    st.header("Generation")
    max_new = st.slider("max_new_tokens", 16, 1024, 256, 16)
    do_sample = st.checkbox("Sampling", value=False)
    temperature = st.slider("temperature", 0.0, 2.0, 0.7, 0.05,
                           disabled=not do_sample)
    top_p = st.slider("top_p", 0.1, 1.0, 0.9, 0.05, disabled=not do_sample)
    rep_pen = st.slider("repetition_penalty", 1.0, 2.0, 1.1, 0.05)
    if st.button("🔄 Reload model"):
        st.session_state.pop("llm", None)
        st.session_state.pop("llm_key", None)


@st.cache_resource(show_spinner="Loading ONNX model...")
def _load(model_dir: str, num_threads, sys_prompt):
    D.ensure_scripts_on_path()
    sys.path.insert(0, str(D.REPO_ROOT))
    from sdk.inference import OnnxLLM
    return OnnxLLM(model_dir, num_threads=num_threads or None,
                   system_prompt=sys_prompt or None)


try:
    llm = _load(str(choice), int(threads), system_prompt)
except Exception as exc:  # noqa: BLE001 - surface any load error to the UI
    st.error(f"Failed to load model: {exc}")
    st.stop()

# ---- chat -----------------------------------------------------------------
if "chat" not in st.session_state:
    st.session_state.chat = []

for role, content in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(content)

prompt = st.chat_input("Message the model...")
if prompt:
    st.session_state.chat.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    from sdk.inference import GenerationConfig
    cfg = GenerationConfig(max_new_tokens=int(max_new), do_sample=do_sample,
                           temperature=temperature, top_p=top_p,
                           repetition_penalty=rep_pen)
    with st.chat_message("assistant"):
        with st.spinner("Generating on CPU..."):
            try:
                reply = llm.generate(prompt, cfg)
            except Exception as exc:  # noqa: BLE001
                reply = f"Generation error: {exc}"
        st.markdown(reply)
    st.session_state.chat.append(("assistant", reply))

if st.session_state.chat and st.button("Clear chat"):
    st.session_state.chat = []
    st.rerun()

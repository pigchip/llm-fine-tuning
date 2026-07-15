"""Evaluate both models, run the Copilot CLI judge, and build the compare report."""
import sys
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "pages"
        else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))

import streamlit as st

from lib import discovery as D
from lib import runner as R
from lib import ui

st.set_page_config(page_title="Evaluate & Judge", page_icon="⚖️", layout="wide")
ui.page_loader()
st.title("⚖️ Evaluate & Judge")
st.caption("Score generations with SOTA metrics, run the Copilot CLI as an AI "
           "judge, and assemble the compare report.")

eval_tab, judge_tab, cmp_tab = st.tabs(
    ["Evaluate", "AI judge (Copilot CLI)", "Compare report"])

# --------------------------------------------------------------------------
def _question_sources() -> dict:
    """Map label -> relative path for every usable question set: the val split,
    each ingested knowledge set (alpaca.jsonl), and generated eval sets."""
    opts = {}
    val = D.REPO_ROOT / "data" / "processed" / "val.jsonl"
    if val.exists():
        opts["val split (data/processed/val.jsonl)"] = "data/processed/val.jsonl"
    for e in D.list_ingested():
        if e.get("has_alpaca"):
            p = (e["path"] / "alpaca.jsonl").relative_to(D.REPO_ROOT)
            opts[f"ingestion knowledge: {e['source_type']}/{e['slug']} "
                 f"({e['alpaca']} Q)"] = str(p)
    gen_dir = D.REPO_ROOT / "eval" / "generated"
    if gen_dir.exists():
        for p in sorted(gen_dir.glob("*_eval.jsonl")):
            n = D.count_lines(p)
            opts[f"generated (new): {p.name} ({n} Q)"] = str(
                p.relative_to(D.REPO_ROOT))
    if not opts:
        opts["val split (data/processed/val.jsonl)"] = "data/processed/val.jsonl"
    return opts


with eval_tab:
    st.subheader("Per-model evaluation")
    st.caption("Merged models use `scripts/30_evaluate.py` (GPU, teacher-forced "
               "loss + perplexity + generations). ONNX models use "
               "`scripts/34_eval_onnx.py` (CPU, reference metrics + generations). "
               "Both write `<tag>_scored.jsonl` for the AI judge.")

    with st.expander("Generate NEW eval questions from ingestion knowledge"):
        st.caption("Wraps `scripts/36_gen_eval_questions.py`: uses the Copilot "
                   "CLI to write fresh held-out Q&A from an ingested source's "
                   "documents (de-duplicated against the training questions) to "
                   "`eval/generated/<slug>_eval.jsonl`. Then evaluate a model on "
                   "it and reference-judge the answers.")
        ing = [e for e in D.list_ingested()]
        if not ing:
            st.info("No ingested sources yet. Ingest data first (Ingestion page).")
        else:
            glabels = {f"{e['source_type']}/{e['slug']} "
                       f"({e['documents']} docs)": e for e in ing}
            gsel = st.selectbox("Ingested source", list(glabels), key="gq_src")
            e = glabels[gsel]
            c1, c2, c3 = st.columns(3)
            per_doc = c1.number_input("Questions per doc (--per-doc)", 1, 20, 4,
                                      key="gq_perdoc")
            num = c2.number_input("Max questions to keep (--num)", 1, 500, 20,
                                  key="gq_num")
            gmodel = c3.text_input("Copilot model (--model, optional)", value="",
                                   key="gq_model")
            if st.button("Generate new questions", key="gq_btn"):
                cmd = [D.PYTHON, "scripts/36_gen_eval_questions.py",
                       "--dir", str(e["path"].relative_to(D.REPO_ROOT)),
                       "--per-doc", str(per_doc), "--num", str(num)]
                if gmodel:
                    cmd += ["--model", gmodel]
                ph = st.empty()
                code, _ = R.run_and_stream(cmd, placeholder=ph)
                (st.success if code == 0 else st.error)(f"Exit {code}.")

    backend = st.radio("Backend", ["Merged (HF / GPU)", "ONNX INT4 (CPU)"],
                       horizontal=True, key="ev_backend")
    qsources = _question_sources()
    qlabel = st.selectbox("Question source (--val)", list(qsources), key="ev_qsrc")
    val = qsources[qlabel]

    if backend == "Merged (HF / GPU)":
        tag = st.selectbox("Model", D.TAGS,
                          format_func=lambda t: D.MODELS[t]["label"], key="ev_tag")
        m = D.MODELS[tag]
        gen_limit = st.number_input("Scored generations (--gen-limit)", 1, 500, 50)
        model_dir = st.text_input("Merged model dir (--model)",
                                 value=str(m["merged"].relative_to(D.REPO_ROOT)))
        if st.button("Run evaluation", type="primary", key="ev_btn"):
            ph = st.empty()
            code, _ = R.run_and_stream(
                [D.PYTHON, "scripts/30_evaluate.py", "--model", model_dir,
                 "--tag", tag, "--template", m["template"], "--val", val,
                 "--gen-limit", str(gen_limit)], placeholder=ph)
            (st.success if code == 0 else st.error)(f"Exit {code}.")
    else:
        onnx_dirs = D.list_onnx_models()
        if not onnx_dirs:
            st.info("No ONNX models yet. Export one in the Merge & Export page.")
            tag = None
        else:
            onames = {p.name: p for p in onnx_dirs}
            osel = st.selectbox("ONNX model", list(onames), key="ev_onnx_sel")
            odir = onames[osel]
            c1, c2 = st.columns(2)
            tag = c1.text_input("Result tag (--tag)", value=f"{osel}-onnx",
                                key=f"ev_onnx_tag_{osel}")
            gen_limit = c2.number_input(
                "Scored generations (--gen-limit)", 1, 500, 20,
                key="ev_onnx_gl",
                help="ONNX inference is CPU-only and generates one token at a "
                     "time; keep this low (5-20) so the run finishes quickly.")
            c3, c4 = st.columns(2)
            max_new = c3.number_input(
                "Max new tokens (--max-new-tokens)", 64, 2048, 512, step=64,
                key="ev_onnx_mnt",
                help="Upper bound on generated tokens per answer. Reasoning "
                     "models need room to finish; raise if answers look "
                     "cut off.")
            keep_think = c4.checkbox(
                "Keep <think> reasoning (--think)", value=False,
                key="ev_onnx_think",
                help="Off (recommended): Qwen3 answers directly so the ANSWER "
                     "is graded, not the reasoning. On: keeps the long "
                     "<think> block (slower on CPU, may truncate the answer).")
            if st.button("Run ONNX evaluation", type="primary",
                         key="ev_onnx_btn", disabled=not tag):
                ph = st.empty()
                cmd = [D.PYTHON, "scripts/34_eval_onnx.py", "--onnx",
                       str(odir.relative_to(D.REPO_ROOT)), "--tag", tag,
                       "--val", val, "--gen-limit", str(gen_limit),
                       "--max-new-tokens", str(int(max_new))]
                if keep_think:
                    cmd.append("--think")
                code, _ = R.run_and_stream(cmd, placeholder=ph)
                (st.success if code == 0 else st.error)(f"Exit {code}.")
    if tag:
        mfile = D.EVAL_RESULTS / f"{tag}_metrics.json"
        metrics = D.read_json(mfile)
        if metrics:
            st.write(f"**{tag} metrics:**")
            st.json(metrics)

# --------------------------------------------------------------------------
with judge_tab:
    st.subheader("Copilot CLI as AI judge")

    scored_tags = sorted(
        p.name[: -len("_scored.jsonl")]
        for p in (D.EVAL_RESULTS.glob("*_scored.jsonl")
                  if D.EVAL_RESULTS.exists() else []))

    mode = st.radio(
        "Judge mode",
        ["Reference-graded (single model vs gold answers)",
         "Pairwise (A vs B)"],
        key="judge_mode")

    if mode.startswith("Reference"):
        st.caption("Wraps `scripts/35_judge_reference.py`: the Copilot CLI grades "
                   "one model's answers against the KNOWN gold answers, item by "
                   "item (score 1-10 + correct/partial/incorrect). Use this on an "
                   "ingestion-knowledge or generated-questions eval to measure "
                   "how good the answers actually are.")
        if not scored_tags:
            st.warning("No `<tag>_scored.jsonl` yet. Run an evaluation first.")
        else:
            rdef = next((t for t in scored_tags if t.endswith("-onnx")),
                        scored_tags[0])
            c1, c2 = st.columns(2)
            rtag = c1.selectbox("Model to grade", scored_tags,
                                index=scored_tags.index(rdef), key="rjudge_tag")
            rlimit = c2.number_input("Items to judge (--limit, 0 = all)",
                                     0, 500, 20, key="rjudge_limit")
            rmodel = st.text_input("Judge model (--judge-model, optional)",
                                   value="", key="rjudge_model")
            if st.button("Run reference judge", type="primary",
                         key="rjudge_btn"):
                cmd = [D.PYTHON, "scripts/35_judge_reference.py", "--tag", rtag,
                       "--limit", str(rlimit)]
                if rmodel:
                    cmd += ["--judge-model", rmodel]
                ph = st.empty()
                code, _ = R.run_and_stream(cmd, placeholder=ph)
                (st.success if code == 0 else st.error)(f"Exit {code}.")
            rj = D.read_json(D.EVAL_RESULTS / f"{rtag}_reference_judge.json")
            if rj:
                st.write(f"**{rtag} - reference judge:**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Avg score (1-10)", rj.get("avg_score", "-"))
                m2.metric("Accuracy (correct)",
                          f"{rj.get('accuracy', 0) * 100:.0f}%")
                m3.metric("Items", rj.get("num_items", 0))
                st.json(rj)
    else:
        st.caption("Wraps `scripts/32_judge.py` - pairwise A/B judging of any two "
                   "scored generation sets. Needs an authenticated `copilot` on "
                   "PATH.")
        if len(scored_tags) < 2:
            st.warning("Need at least two `<tag>_scored.jsonl` files. Run "
                       "evaluation for two models first.")
        else:
            defaults = [t for t in D.TAGS if t in scored_tags]
            d_a = defaults[0] if defaults else scored_tags[0]
            d_b = (defaults[1] if len(defaults) > 1
                   else next((t for t in scored_tags if t != d_a),
                             scored_tags[0]))
            c1, c2 = st.columns(2)
            tag_a = c1.selectbox("Model A", scored_tags,
                                 index=scored_tags.index(d_a), key="judge_a")
            tag_b = c2.selectbox("Model B", scored_tags,
                                 index=scored_tags.index(d_b), key="judge_b")
            st.caption("Tip: judge the ONNX tag against its merged model to "
                       "measure quality lost to quantization.")
            c3, c4 = st.columns(2)
            limit = c3.number_input("Items to judge (--limit, 0 = all)",
                                    0, 500, 20)
            judge_model = c4.text_input("Judge model (--judge-model, optional)",
                                        value="")
            if tag_a == tag_b:
                st.warning("Pick two different tags to compare.")
            if st.button("Run judge", type="primary", key="judge_btn",
                         disabled=(tag_a == tag_b)):
                cmd = [D.PYTHON, "scripts/32_judge.py"]
                for t in (tag_a, tag_b):
                    cmd += ["--model", f"{t}:eval/results/{t}_scored.jsonl"]
                cmd += ["--limit", str(limit)]
                if judge_model:
                    cmd += ["--judge-model", judge_model]
                ph = st.empty()
                code, _ = R.run_and_stream(cmd, placeholder=ph)
                (st.success if code == 0 else st.error)(f"Exit {code}.")
        jr = D.read_json(D.EVAL_RESULTS / "judge_results.json")
        if jr:
            st.write("**Judge results:**")
            st.json(jr)

# --------------------------------------------------------------------------
with cmp_tab:
    st.subheader("Compare report (loss + metrics)")
    st.caption("Wraps `scripts/31_compare_report.py`.")
    if st.button("Build compare report", type="primary", key="cmp_btn"):
        cmd = [D.PYTHON, "scripts/31_compare_report.py"]
        for t in D.TAGS:
            cmd += ["--model", f"{t}:{D.MODELS[t]['save'].relative_to(D.REPO_ROOT)}"]
        ph = st.empty()
        code, _ = R.run_and_stream(cmd, placeholder=ph)
        (st.success if code == 0 else st.error)(f"Exit {code}.")
    md = D.EVAL_RESULTS / "report.md"
    if md.exists():
        st.markdown(md.read_text(encoding="utf-8"))
        png = D.EVAL_RESULTS / "loss_curves.png"
        if png.exists():
            st.image(str(png), caption="Loss curves")

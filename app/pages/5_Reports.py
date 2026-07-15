"""Reports: generate the comparison PDF, store it, and view it inline."""
import sys
from pathlib import Path

_APP = (Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "pages"
        else Path(__file__).resolve().parent)
sys.path.insert(0, str(_APP))

import streamlit as st

from lib import discovery as D
from lib import runner as R
from lib import pdf_store, pdf_view
from lib import ui

st.set_page_config(page_title="Reports", page_icon="📊", layout="wide")
ui.page_loader()
st.title("📊 Comparison reports")
st.caption("Generate the PDF comparison (declares the quality winner), store it "
           "in the archive with metadata, and read it in the built-in viewer.")

gen_tab, store_tab = st.tabs(["Generate", "Stored reports + viewer"])

# --------------------------------------------------------------------------
with gen_tab:
    st.subheader("Generate `comparison_report.pdf`")
    st.caption("Wraps `scripts/33_report_pdf.py`. Reads metrics / scored / judge "
               "artifacts from `eval/results/`.")
    c1, c2, c3 = st.columns(3)
    no_bert = c1.checkbox("Skip BERTScore (faster)", value=True)
    samples = c2.number_input("Qualitative samples", 0, 10, 3)
    label = c3.text_input("Archive label (optional)", value="")

    if st.button("Generate PDF", type="primary"):
        cmd = [D.PYTHON, "scripts/33_report_pdf.py", "--samples", str(samples)]
        if no_bert:
            cmd.append("--no-bertscore")
        ph = st.empty()
        code, _ = R.run_and_stream(cmd, placeholder=ph)
        pdf_path = D.EVAL_RESULTS / "comparison_report.pdf"
        if code == 0 and pdf_path.exists():
            st.success("Report generated.")
            summary = D.read_json(D.EVAL_RESULTS / "comparison_summary.json") or {}
            if summary.get("winner"):
                st.metric("Overall winner", str(summary["winner"]).upper(),
                          f"margin {summary.get('margin')}")
            try:
                entry = pdf_store.archive_report(label=label)
                st.success(f"Stored in archive as `{entry['filename']}`.")
            except FileNotFoundError as exc:
                st.error(str(exc))
        else:
            st.error(f"Generation failed (exit {code}). See log above. You may "
                     "need to run Evaluate & Judge first.")

# --------------------------------------------------------------------------
with store_tab:
    st.subheader("Stored reports")
    entries = pdf_store.load_index()
    if not entries:
        st.info("No stored reports yet. Generate one in the first tab.")
    else:
        table = [{
            "created": e["created_at"], "label": e.get("label") or "-",
            "winner": (e.get("winner") or "-"),
            "size": e.get("size", "-"), "file": e["filename"],
        } for e in entries]
        st.dataframe(table, use_container_width=True, hide_index=True)

        options = {f"{e['created_at']}  {e.get('label') or ''}  "
                   f"[{e.get('winner') or '?'}]": e for e in entries}
        pick = st.selectbox("Open a report", list(options.keys()))
        entry = options[pick]
        fp = pdf_store.entry_path(entry)

        cc1, cc2, cc3 = st.columns(3)
        if fp.exists():
            cc1.download_button("⬇ Download PDF", data=fp.read_bytes(),
                                file_name=entry["filename"],
                                mime="application/pdf")
        dpi = cc2.slider("Viewer quality (DPI)", 72, 180, 110, 2)
        if cc3.button("🗑 Delete", key="del"):
            pdf_store.delete_entry(entry["id"])
            st.rerun()

        comp = entry.get("composite") or {}
        if comp:
            st.write("**Composite scores:** " +
                     "  ".join(f"{k}: {v:.3f}" for k, v in comp.items()))

        st.divider()
        st.subheader("Built-in viewer")
        if not fp.exists():
            st.error("Archived file is missing on disk.")
        else:
            try:
                pages = pdf_view.render_pages(fp, dpi=dpi, max_pages=20)
                st.caption(f"{len(pages)} page(s)")
                for i, png in enumerate(pages, 1):
                    st.image(png, use_container_width=True,
                             caption=f"Page {i}")
            except ImportError as exc:
                st.error(str(exc))

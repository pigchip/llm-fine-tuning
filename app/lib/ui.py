"""Shared UI helpers for the Streamlit app."""
from __future__ import annotations

# A centered, full-viewport loading overlay shown while a page renders. It is
# non-blocking (pointer-events: none) and auto-fades via CSS, so it is safe even
# when a page calls st.stop() or raises: it never needs an explicit teardown and
# never traps the user behind a spinner.
_OVERLAY_HTML = """
<style>
@keyframes qd-spin { to { transform: rotate(360deg); } }
@keyframes qd-fade {
  0%, 60% { opacity: 1; }
  100% { opacity: 0; visibility: hidden; }
}
.qd-loading-overlay {
  position: fixed;
  inset: 0;
  z-index: 2147483000;
  display: flex;
  flex-direction: column;
  gap: 0.9rem;
  align-items: center;
  justify-content: center;
  background: rgba(14, 17, 23, 0.55);
  backdrop-filter: blur(2px);
  -webkit-backdrop-filter: blur(2px);
  pointer-events: none;
  animation: qd-fade 1.6s ease forwards;
}
.qd-loading-spinner {
  width: 54px;
  height: 54px;
  border-radius: 50%;
  border: 5px solid rgba(255, 255, 255, 0.22);
  border-top-color: #ff4b4b;
  animation: qd-spin 0.8s linear infinite;
}
.qd-loading-text {
  color: #fff;
  font-size: 0.95rem;
  font-weight: 500;
  letter-spacing: 0.02em;
}
</style>
<div class="qd-loading-overlay">
  <div class="qd-loading-spinner"></div>
  <div class="qd-loading-text">__TEXT__</div>
</div>
"""


def page_loader(text: str = "Loading...") -> None:
    """Render a centered loading spinner overlay for the current page render.

    Call it once, right after st.set_page_config. The overlay fades out on its
    own, so no teardown call is required.
    """
    import streamlit as st  # noqa: PLC0415

    st.markdown(_OVERLAY_HTML.replace("__TEXT__", text), unsafe_allow_html=True)


# A blocking MODAL overlay for long actions. Unlike page_loader it does NOT fade
# and it captures pointer events, so the user cannot click while a job runs. The
# caller renders it into an st.empty() and clears that placeholder when done.
_BUSY_HTML = """
<style>
@keyframes qd-spin { to { transform: rotate(360deg); } }
.qd-busy-overlay {
  position: fixed;
  inset: 0;
  z-index: 2147483001;
  display: flex;
  flex-direction: column;
  gap: 0.9rem;
  align-items: center;
  justify-content: center;
  background: rgba(14, 17, 23, 0.68);
  backdrop-filter: blur(3px);
  -webkit-backdrop-filter: blur(3px);
  pointer-events: auto;
}
.qd-busy-spinner {
  width: 58px;
  height: 58px;
  border-radius: 50%;
  border: 5px solid rgba(255, 255, 255, 0.22);
  border-top-color: #ff4b4b;
  animation: qd-spin 0.8s linear infinite;
}
.qd-busy-text {
  color: #fff;
  font-size: 1.0rem;
  font-weight: 600;
  letter-spacing: 0.02em;
}
.qd-busy-sub {
  color: rgba(255, 255, 255, 0.75);
  font-size: 0.82rem;
}
</style>
<div class="qd-busy-overlay">
  <div class="qd-busy-spinner"></div>
  <div class="qd-busy-text">__TEXT__</div>
  <div class="qd-busy-sub">__SUB__</div>
</div>
"""


def busy_overlay(placeholder, text: str = "Working...",
                 sub: str = "Please wait, do not close this tab.") -> None:
    """Render a blocking modal overlay into `placeholder` (an st.empty()).

    Clear it by calling placeholder.empty() once the action finishes.
    """
    html = _BUSY_HTML.replace("__TEXT__", text).replace("__SUB__", sub)
    placeholder.markdown(html, unsafe_allow_html=True)

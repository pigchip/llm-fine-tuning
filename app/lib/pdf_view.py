"""Built-in PDF viewer helpers: render PDF pages to PNG images via PyMuPDF.

Used by the Reports page so reports display inline (no browser plugin / external
app). Import is lazy so the rest of the app works even if pymupdf is missing.
"""
from __future__ import annotations

from pathlib import Path


def _import_fitz():
    try:
        import fitz  # PyMuPDF  # noqa: PLC0415

        return fitz
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyMuPDF is required for the built-in PDF viewer. Install it with "
            "`pip install pymupdf` (or `pip install -r app/requirements.txt`)."
        ) from exc


def page_count(source) -> int:
    fitz = _import_fitz()
    if isinstance(source, (bytes, bytearray)):
        doc = fitz.open(stream=bytes(source), filetype="pdf")
    else:
        doc = fitz.open(str(source))
    try:
        return doc.page_count
    finally:
        doc.close()


def render_pages(source, dpi: int = 110, max_pages: int | None = None) -> list[bytes]:
    """Render a PDF (path or bytes) to a list of PNG-encoded page images."""
    fitz = _import_fitz()
    if isinstance(source, (bytes, bytearray)):
        doc = fitz.open(stream=bytes(source), filetype="pdf")
    else:
        doc = fitz.open(str(source))
    images: list[bytes] = []
    try:
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        n = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
        for i in range(n):
            pix = doc.load_page(i).get_pixmap(matrix=mat, alpha=False)
            images.append(pix.tobytes("png"))
    finally:
        doc.close()
    return images


def read_bytes(source) -> bytes:
    p = Path(source)
    return p.read_bytes()

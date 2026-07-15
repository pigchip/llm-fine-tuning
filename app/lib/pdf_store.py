"""Store (archive) generated comparison PDFs with metadata + a history index.

Each archived report is copied to reports/archive/<timestamp>_<slug>.pdf and
recorded in reports/index.json (newest first). Winner / composite metadata is
read from the sidecar `eval/results/comparison_summary.json` that
scripts/33_report_pdf.py writes next to the PDF.
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from lib import discovery as D

INDEX = D.REPORTS / "index.json"
DEFAULT_PDF = D.EVAL_RESULTS / "comparison_report.pdf"
DEFAULT_SUMMARY = D.EVAL_RESULTS / "comparison_summary.json"


def _slug(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9._-]+", "-", (text or "").strip()).strip("-")
    return text[:48] or "report"


def load_index() -> list[dict]:
    if not INDEX.exists():
        return []
    try:
        data = json.loads(INDEX.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_index(entries: list[dict]) -> None:
    D.REPORTS.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def archive_report(
    pdf_path: Path = DEFAULT_PDF,
    summary_path: Path = DEFAULT_SUMMARY,
    label: str = "",
) -> dict:
    """Copy the PDF into the archive and record it. Returns the index entry.

    Raises FileNotFoundError if the PDF does not exist.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"No PDF at {pdf_path}; generate it first.")

    D.ARCHIVE.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    stamp = ts.strftime("%Y%m%d_%H%M%S")
    dest_name = f"{stamp}_{_slug(label)}.pdf"
    dest = D.ARCHIVE / dest_name
    shutil.copy2(pdf_path, dest)

    summary = D.read_json(summary_path) or {}
    entry = {
        "id": stamp,
        "created_at": ts.isoformat(timespec="seconds"),
        "label": label,
        "filename": dest_name,
        "path": str(dest.relative_to(D.REPO_ROOT)),
        "winner": summary.get("winner"),
        "composite": summary.get("composite"),
        "margin": summary.get("margin"),
        "dimensions": summary.get("dimensions"),
        "size": D.human_size(dest.stat().st_size),
    }
    entries = load_index()
    entries.insert(0, entry)
    _save_index(entries)
    return entry


def delete_entry(entry_id: str) -> bool:
    entries = load_index()
    kept, removed = [], None
    for e in entries:
        if e.get("id") == entry_id:
            removed = e
        else:
            kept.append(e)
    if removed is None:
        return False
    fp = D.REPO_ROOT / removed.get("path", "")
    try:
        if fp.exists():
            fp.unlink()
    except OSError:
        pass
    _save_index(kept)
    return True


def entry_path(entry: dict) -> Path:
    return D.REPO_ROOT / entry.get("path", "")

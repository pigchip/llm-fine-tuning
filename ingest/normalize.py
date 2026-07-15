from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from ingest.schema import Document

REPO_ROOT = Path(__file__).resolve().parents[1]


def slugify(text: str) -> str:
    value = text.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "source"


def ingest_dir(source_type: str, slug: str) -> Path:
    return REPO_ROOT / "data" / "ingest" / source_type / slug


def prepare_output(source_type: str, slug: str) -> Path:
    out_dir = ingest_dir(source_type, slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_documents(docs: Iterable[Document], out_dir: Path) -> Path:
    path = out_dir / "documents.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
    return path


def write_meta(meta: dict, out_dir: Path) -> Path:
    path = out_dir / "meta.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def write_alpaca(records: Iterable[dict], out_dir: Path) -> Path:
    path = out_dir / "alpaca.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def read_documents(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

#!/usr/bin/env python3
"""06_convert_ingested.py - generate Alpaca knowledge pairs for a source that
was already ingested, reading its stored documents.jsonl (no re-scraping).

The ingestion step only writes alpaca.jsonl when knowledge generation is
enabled. This script lets you convert an existing ingested source afterwards,
writing alpaca.jsonl into the same directory and updating meta.json.

Usage:
    python scripts/06_convert_ingested.py --source-type website --slug www.w3.org
    python scripts/06_convert_ingested.py --dir data/ingest/files/README
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ingest import knowledge, normalize  # noqa: E402
from ingest.schema import Document  # noqa: E402

INGEST_ROOT = REPO_ROOT / "data" / "ingest"
_DOC_FIELDS = {f.name for f in fields(Document)}


def _to_document(rec: dict) -> Document:
    kwargs = {key: rec.get(key) for key in _DOC_FIELDS if key in rec}
    for required in ("id", "source", "source_type"):
        kwargs.setdefault(required, "")
    if kwargs.get("metadata") is None:
        kwargs["metadata"] = {}
    return Document(**kwargs)


def _load_documents(ingested_dir: Path) -> list[Document]:
    docs_path = ingested_dir / "documents.jsonl"
    if not docs_path.exists():
        raise FileNotFoundError(f"No documents.jsonl in {ingested_dir}")
    return [_to_document(rec) for rec in normalize.read_documents(docs_path)]


def _progress(done: int, total: int, produced: int) -> None:
    print(f"==> Knowledge progress: {done}/{total}, {produced} pair(s)", flush=True)


def convert_dir(
    ingested_dir: Path | str,
    per_doc: int = 3,
    limit: int = 0,
    copilot_bin: str = "copilot",
    model: str = "",
    timeout: int = 180,
    force: bool = False,
) -> Path | None:
    """Generate alpaca.jsonl for an ingested directory. Returns the path, or
    None if no pairs were produced. Skips work if alpaca.jsonl already exists
    unless force is True."""
    ingested_dir = Path(ingested_dir)
    alpaca_path = ingested_dir / "alpaca.jsonl"
    if alpaca_path.exists() and not force:
        print(f"==> Already converted: {alpaca_path}", flush=True)
        return alpaca_path

    docs = _load_documents(ingested_dir)
    print(f"==> Converting {len(docs)} document(s) in {ingested_dir.name}...",
          flush=True)
    records = knowledge.extract_pairs(
        docs,
        per_doc=per_doc,
        limit=limit,
        copilot_bin=copilot_bin,
        model=model,
        timeout=timeout,
        progress=_progress,
    )
    if not records:
        print("WARNING: no knowledge pairs were produced. Copilot may be "
              "missing, unauthenticated, or the documents may be empty.")
        return None

    out = normalize.write_alpaca(records, ingested_dir)
    meta_path = ingested_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    meta.setdefault("counts", {})["alpaca"] = len(records)
    meta["alpaca_path"] = str(out)
    normalize.write_meta(meta, ingested_dir)
    print(f"==> Wrote {len(records)} pair(s) -> {out}", flush=True)
    return out


def _resolve_dir(args: argparse.Namespace, ap: argparse.ArgumentParser) -> Path:
    if args.dir:
        return Path(args.dir)
    if not (args.source_type and args.slug):
        ap.error("provide --dir, or both --source-type and --slug")
    return INGEST_ROOT / args.source_type / args.slug


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-type", help="ingested source type, e.g. website")
    ap.add_argument("--slug", help="ingested source slug, e.g. www.w3.org")
    ap.add_argument("--dir", help="path to the ingested directory directly")
    ap.add_argument("--per-doc", type=int, default=3,
                    help="knowledge pairs to request per document")
    ap.add_argument("--kn-limit", type=int, default=0,
                    help="document limit, 0 means all documents")
    ap.add_argument("--model", default="",
                    help="Copilot model for knowledge extraction")
    ap.add_argument("--copilot-bin", default="copilot",
                    help="Copilot executable for knowledge extraction")
    ap.add_argument("--kn-timeout", type=int, default=180,
                    help="knowledge extraction timeout per document")
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if alpaca.jsonl already exists")
    args = ap.parse_args()

    ingested_dir = _resolve_dir(args, ap)
    if not ingested_dir.exists():
        print(f"ERROR: ingested directory not found: {ingested_dir}",
              file=sys.stderr)
        return 2
    try:
        out = convert_dir(
            ingested_dir,
            per_doc=args.per_doc,
            limit=args.kn_limit,
            copilot_bin=args.copilot_bin,
            model=args.model,
            timeout=args.kn_timeout,
            force=args.force,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main())

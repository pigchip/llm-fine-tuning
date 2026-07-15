#!/usr/bin/env python3
"""36_gen_eval_questions.py - generate NEW held-out evaluation questions from an
already-ingested source, grounded in its stored documents.jsonl.

This produces fresh instruction/output pairs (Alpaca format) that are NOT part
of the training set, so you can measure how well a fine-tuned model generalizes
to the ingestion knowledge (not just recalls the exact training questions). It
reuses the same Copilot-CLI knowledge extractor used during ingestion
(``ingest.knowledge.extract_pairs``) and de-duplicates the generated questions
against the source's training ``alpaca.jsonl``.

Flow:
    1. This script -> eval/generated/<slug>_eval.jsonl  (new Q + gold answers)
    2. python scripts/34_eval_onnx.py --onnx <dir> --tag <t> \
           --val eval/generated/<slug>_eval.jsonl        (model answers them)
    3. python scripts/35_judge_reference.py --tag <t>    (grade vs gold answers)

Usage:
    python scripts/36_gen_eval_questions.py --source-type files --slug README \
        --per-doc 4 --num 20
    python scripts/36_gen_eval_questions.py --dir data/ingest/git/pigchip --num 30

Needs an authenticated ``copilot`` on PATH; no GPU.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ingest import knowledge, normalize  # noqa: E402
from ingest.schema import Document  # noqa: E402

INGEST_ROOT = REPO_ROOT / "data" / "ingest"
GEN_DIR = REPO_ROOT / "eval" / "generated"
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


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _progress(done: int, total: int, produced: int) -> None:
    print(f"==> Knowledge progress: {done}/{total}, {produced} pair(s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-type", help="ingested source type, e.g. files")
    ap.add_argument("--slug", help="ingested source slug, e.g. README")
    ap.add_argument("--dir", help="path to the ingested directory directly")
    ap.add_argument("--per-doc", type=int, default=4,
                    help="questions to request per document")
    ap.add_argument("--doc-limit", type=int, default=0,
                    help="document limit, 0 = all documents")
    ap.add_argument("--num", type=int, default=20,
                    help="cap on total generated questions kept (0 = all)")
    ap.add_argument("--model", default="",
                    help="Copilot model for question generation")
    ap.add_argument("--copilot-bin", default="copilot",
                    help="Copilot executable")
    ap.add_argument("--timeout", type=int, default=180,
                    help="generation timeout per document")
    ap.add_argument("--no-dedup", action="store_true",
                    help="keep questions even if they match training ones")
    ap.add_argument("--out", type=Path, default=None,
                    help="output jsonl (default eval/generated/<slug>_eval.jsonl)")
    args = ap.parse_args()

    if args.dir:
        ingested_dir = Path(args.dir)
    elif args.source_type and args.slug:
        ingested_dir = INGEST_ROOT / args.source_type / args.slug
    else:
        ap.error("provide --dir, or both --source-type and --slug")

    if not ingested_dir.exists():
        print(f"ERROR: ingested directory not found: {ingested_dir}",
              file=sys.stderr)
        return 2

    slug = ingested_dir.name
    out_path = args.out or (GEN_DIR / f"{slug}_eval.jsonl")

    # availability probe
    import subprocess  # noqa: PLC0415
    import shlex  # noqa: PLC0415
    probe = subprocess.run(
        shlex.split(args.copilot_bin) + ["--version"],
        capture_output=True, text=True)
    if probe.returncode != 0:
        print(f"WARNING: Copilot CLI '{args.copilot_bin}' not available; "
              "cannot generate questions.")
        return 1

    try:
        docs = _load_documents(ingested_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"==> Generating new eval questions from {len(docs)} document(s) in "
          f"{ingested_dir.name}...", flush=True)
    records = knowledge.extract_pairs(
        docs,
        per_doc=args.per_doc,
        limit=args.doc_limit,
        copilot_bin=args.copilot_bin,
        model=args.model,
        timeout=args.timeout,
        progress=_progress,
    )
    if not records:
        print("WARNING: no questions were produced. Copilot may be missing, "
              "unauthenticated, or the documents may be empty.")
        return 1

    # De-duplicate against the training questions (source alpaca.jsonl) and
    # against each other, so the eval set is genuinely held out.
    seen: set[str] = set()
    train_alpaca = ingested_dir / "alpaca.jsonl"
    if train_alpaca.exists() and not args.no_dedup:
        for line in train_alpaca.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(_norm(json.loads(line).get("instruction", "")))
            except json.JSONDecodeError:
                continue

    kept: list[dict] = []
    for rec in records:
        key = _norm(rec.get("instruction", ""))
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append({
            "instruction": rec.get("instruction", ""),
            "input": rec.get("input", ""),
            "output": rec.get("output", ""),
        })
        if args.num and len(kept) >= args.num:
            break

    if not kept:
        print("WARNING: all generated questions duplicated the training set; "
              "nothing kept. Try --per-doc higher or --no-dedup.")
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"==> Wrote {len(kept)} new eval question(s) -> {out_path}")
    print("    Next: evaluate a model on this set, then reference-judge it:")
    print(f"      python scripts/34_eval_onnx.py --onnx <dir> --tag <t> "
          f"--val {out_path}")
    print("      python scripts/35_judge_reference.py --tag <t>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

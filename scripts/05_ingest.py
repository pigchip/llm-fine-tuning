#!/usr/bin/env python3
"""05_ingest.py - Unified ingestion CLI for local and remote sources.

Usage:
    python scripts/05_ingest.py --list
    python scripts/05_ingest.py --source folder --path ./docs
    python scripts/05_ingest.py --source website --url https://example.com
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ingest import enrich, knowledge, normalize, registry  # noqa: E402


def _connector_table() -> str:
    rows = registry.list_connectors()
    headers = ("name", "source_type", "status")
    body = []
    for row in rows:
        if row.get("coming_soon"):
            status = "coming_soon"
        elif row.get("enabled"):
            status = "enabled"
        else:
            status = "disabled"
        body.append((row.get("name", ""), row.get("source_type", ""), status))

    widths = [
        max(len(str(item[index])) for item in [headers, *body])
        for index in range(len(headers))
    ]
    lines = [
        "  ".join(str(headers[index]).ljust(widths[index]) for index in range(len(headers))),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(
        "  ".join(str(row[index]).ljust(widths[index]) for index in range(len(row)))
        for row in body
    )
    return "\n".join(lines)


def _available_source_types() -> list[str]:
    return [item["source_type"] for item in registry.list_connectors()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=_available_source_types(),
                    help="registered source type to ingest")
    ap.add_argument("--url", help="URL for website ingestion")
    ap.add_argument("--path", help="path for folder or archive ingestion")
    ap.add_argument("--files", nargs="+", help="one or more files to ingest")
    ap.add_argument("--repo", help="git repository URL or local path")
    ap.add_argument("--branch", help="git branch to ingest")
    ap.add_argument("--max-pages", type=int, default=20,
                    help="website page limit")
    ap.add_argument("--depth", type=int, default=2,
                    help="website crawl depth")
    ap.add_argument("--no-follow", action="store_false", dest="follow",
                    default=True, help="do not follow website links")
    ap.add_argument("--out", type=Path, help="explicit output directory")
    ap.add_argument("--knowledge", action="store_true",
                    help="also generate Alpaca knowledge pairs")
    ap.add_argument("--per-doc", type=int, default=3,
                    help="knowledge pairs to request per document")
    ap.add_argument("--kn-limit", type=int, default=0,
                    help="knowledge document limit, 0 means all documents")
    ap.add_argument("--model", default="",
                    help="Copilot model for knowledge extraction")
    ap.add_argument("--copilot-bin", default="copilot",
                    help="Copilot executable for knowledge extraction")
    ap.add_argument("--kn-timeout", type=int, default=180,
                    help="knowledge extraction timeout per document")
    ap.add_argument("--no-language", action="store_false", dest="do_language",
                    default=True, help="skip language detection")
    ap.add_argument("--list", action="store_true",
                    help="list registered connectors and exit")
    return ap


def _connector_kwargs(ap: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    if args.source == "website":
        if not args.url:
            ap.error("--source website requires --url")
        return {
            "url": args.url,
            "max_pages": args.max_pages,
            "depth": args.depth,
            "follow": args.follow,
        }
    if args.source in {"folder", "archive"}:
        if not args.path:
            ap.error(f"--source {args.source} requires --path")
        return {"path": args.path}
    if args.source == "files":
        if not args.files:
            ap.error("--source files requires --files")
        return {"files": args.files}
    if args.source == "git":
        if not args.repo:
            ap.error("--source git requires --repo")
        kwargs = {"repo": args.repo}
        if args.branch:
            kwargs["branch"] = args.branch
        return kwargs
    return {}


def _args_summary(args: argparse.Namespace) -> dict:
    keys = [
        "source",
        "url",
        "path",
        "files",
        "repo",
        "branch",
        "max_pages",
        "depth",
        "follow",
        "out",
        "knowledge",
        "per_doc",
        "kn_limit",
        "model",
        "copilot_bin",
        "kn_timeout",
        "do_language",
    ]
    summary = {}
    for key in keys:
        value = getattr(args, key)
        if isinstance(value, Path):
            value = str(value)
        summary[key] = value
    return summary


def _progress(done: int, total: int, produced: int) -> None:
    print(f"==> Knowledge progress: {done}/{total}, {produced} pair(s)")


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    if args.list:
        print(_connector_table())
        return 0
    if not args.source:
        ap.error("--source is required unless --list is used")

    try:
        cls = registry.get_connector(args.source)
    except KeyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(cls, "coming_soon", False) or not getattr(cls, "enabled", True):
        name = getattr(cls, "name", args.source)
        print(f"{name} ({args.source}) is coming soon and is not available yet.")
        return 3

    kwargs = _connector_kwargs(ap, args)
    try:
        run_start = time.perf_counter()
        connector = cls(**kwargs)

        t0 = time.perf_counter()
        print(f"==> Extracting {args.source} source...", flush=True)
        docs = connector.extract()
        extract_seconds = time.perf_counter() - t0
        raw_count = len(docs)
        print(f"==> Raw documents: {raw_count}")

        t0 = time.perf_counter()
        print("==> Enriching documents...", flush=True)
        docs = enrich.enrich(docs, do_language=args.do_language)
        enrich_seconds = time.perf_counter() - t0
        enriched_count = len(docs)
        print(f"==> Enriched documents: {enriched_count}")

        slug = connector.output_slug()
        out_dir = args.out or normalize.prepare_output(args.source, slug)
        out_dir.mkdir(parents=True, exist_ok=True)
        documents_path = normalize.write_documents(docs, out_dir)

        timing = {
            "extract_seconds": round(extract_seconds, 3),
            "enrich_seconds": round(enrich_seconds, 3),
            "knowledge_seconds": 0.0,
            "total_seconds": round(time.perf_counter() - run_start, 3),
        }
        meta = {
            "source_type": args.source,
            "slug": slug,
            "connector": connector.metadata(),
            "counts": {
                "raw": raw_count,
                "enriched": enriched_count,
                "alpaca": 0,
            },
            "timing": timing,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "args": _args_summary(args),
        }
        meta_path = normalize.write_meta(meta, out_dir)
        alpaca_path = None

        if args.knowledge:
            t0 = time.perf_counter()
            print(f"==> Generating knowledge pairs for {enriched_count} document(s)...", flush=True)
            records = knowledge.extract_pairs(
                docs,
                per_doc=args.per_doc,
                limit=args.kn_limit,
                copilot_bin=args.copilot_bin,
                model=args.model,
                timeout=args.kn_timeout,
                progress=_progress,
            )
            timing["knowledge_seconds"] = round(time.perf_counter() - t0, 3)
            meta["counts"]["alpaca"] = len(records)
            if records:
                alpaca_path = normalize.write_alpaca(records, out_dir)
                meta["alpaca_path"] = str(alpaca_path)
            else:
                print("WARNING: no knowledge pairs were produced. Copilot may be missing, unauthenticated, or the documents may be empty.")
            timing["total_seconds"] = round(time.perf_counter() - run_start, 3)
            meta_path = normalize.write_meta(meta, out_dir)

        timing["total_seconds"] = round(time.perf_counter() - run_start, 3)
        meta_path = normalize.write_meta(meta, out_dir)

        print("==> Ingestion complete")
        print(f"==> Output directory: {out_dir}")
        print(f"==> Documents: {documents_path} ({enriched_count} record(s))")
        print(f"==> Meta: {meta_path}")
        if alpaca_path:
            print(f"==> Alpaca: {alpaca_path} ({meta['counts']['alpaca']} record(s))")
        print(f"==> Elapsed: {timing['total_seconds']}s "
              f"(extract {timing['extract_seconds']}s, enrich {timing['enrich_seconds']}s, "
              f"knowledge {timing['knowledge_seconds']}s)")
        return 0
    except NotImplementedError as exc:
        print(f"ERROR: connector is not implemented yet: {exc}", file=sys.stderr)
        return 3
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

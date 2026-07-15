#!/usr/bin/env python3
"""07_build_training_set.py - build data/processed/train.jsonl and val.jsonl
from one or more ingested sources.

For each selected source it uses the stored alpaca.jsonl. If a source has not
been converted yet and --auto-convert is set, it generates alpaca.jsonl first
(via 06_convert_ingested.convert_dir). All records are merged, deduplicated by
(instruction, input, output), shuffled and split into train/val.

Usage:
    python scripts/07_build_training_set.py --all --auto-convert
    python scripts/07_build_training_set.py \
        --source website/www.w3.org --source git/pigchip --val-ratio 0.1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

INGEST_ROOT = REPO_ROOT / "data" / "ingest"

_spec = importlib.util.spec_from_file_location(
    "convert_ingested", REPO_ROOT / "scripts" / "06_convert_ingested.py")
_convert = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_convert)
convert_dir = _convert.convert_dir


def _iter_source_dirs(sources: list[str], use_all: bool) -> list[Path]:
    dirs: list[Path] = []
    if use_all:
        if INGEST_ROOT.exists():
            for type_dir in sorted(p for p in INGEST_ROOT.iterdir() if p.is_dir()):
                if type_dir.name.startswith("_"):
                    continue
                for slug_dir in sorted(p for p in type_dir.iterdir() if p.is_dir()):
                    if (slug_dir / "documents.jsonl").exists():
                        dirs.append(slug_dir)
    for spec in sources:
        spec = spec.strip().strip("/")
        if not spec:
            continue
        d = INGEST_ROOT / spec
        if d not in dirs:
            dirs.append(d)
    return dirs


def _read_alpaca(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            instruction = str(rec.get("instruction", "")).strip()
            output = str(rec.get("output", "")).strip()
            if not instruction or not output:
                continue
            records.append({
                "instruction": instruction,
                "input": str(rec.get("input", "")),
                "output": output,
            })
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", default=[],
                    help="ingested source as 'type/slug' (repeatable)")
    ap.add_argument("--all", action="store_true", dest="use_all",
                    help="use every ingested source that has documents.jsonl")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--auto-convert", action="store_true",
                    help="generate alpaca.jsonl for sources that lack it")
    ap.add_argument("--force-convert", action="store_true",
                    help="re-generate alpaca.jsonl even if it already exists "
                         "(requires --auto-convert)")
    ap.add_argument("--per-doc", type=int, default=3,
                    help="knowledge pairs per document when auto-converting")
    ap.add_argument("--include-synthetic", type=Path, default=None,
                    help="also merge an existing Alpaca jsonl (e.g. the "
                         "synthetic train.jsonl) into the training set")
    ap.add_argument("--model", default="",
                    help="Copilot model for auto-conversion")
    ap.add_argument("--copilot-bin", default="copilot",
                    help="Copilot executable for auto-conversion")
    ap.add_argument("--kn-timeout", type=int, default=180,
                    help="knowledge extraction timeout per document")
    args = ap.parse_args()

    source_dirs = _iter_source_dirs(args.source, args.use_all)
    if not source_dirs and not args.include_synthetic:
        print("ERROR: no sources selected. Use --source type/slug or --all.",
              file=sys.stderr)
        return 2

    all_records: list[dict] = []
    used, skipped = [], []
    for d in source_dirs:
        if not (d / "documents.jsonl").exists():
            print(f"==> Skip (not an ingested source): {d}")
            skipped.append(str(d))
            continue
        alpaca_path = d / "alpaca.jsonl"
        need_convert = not alpaca_path.exists() or (
            args.auto_convert and args.force_convert)
        if need_convert:
            if args.auto_convert:
                print(f"==> Converting {d.relative_to(REPO_ROOT)} to Alpaca...",
                      flush=True)
                out = convert_dir(
                    d, per_doc=args.per_doc, copilot_bin=args.copilot_bin,
                    model=args.model, timeout=args.kn_timeout, force=True)
                if not out or not out.exists():
                    print(f"==> Skip (conversion produced nothing): {d}")
                    skipped.append(str(d))
                    continue
                alpaca_path = out
            else:
                print(f"==> Skip (no alpaca.jsonl, use --auto-convert): {d}")
                skipped.append(str(d))
                continue
        recs = _read_alpaca(alpaca_path)
        all_records.extend(recs)
        used.append(f"{d.relative_to(INGEST_ROOT)} ({len(recs)})")
        print(f"==> {d.relative_to(INGEST_ROOT)}: {len(recs)} record(s)")

    if args.include_synthetic and args.include_synthetic.exists():
        recs = _read_alpaca(args.include_synthetic)
        all_records.extend(recs)
        used.append(f"synthetic:{args.include_synthetic.name} ({len(recs)})")
        print(f"==> synthetic {args.include_synthetic.name}: {len(recs)} record(s)")

    if not all_records:
        print("ERROR: no records collected. Nothing written.", file=sys.stderr)
        return 1

    seen = set()
    unique = []
    for rec in all_records:
        key = (rec["instruction"], rec["input"], rec["output"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    dup_removed = len(all_records) - len(unique)

    rng = random.Random(args.seed)
    rng.shuffle(unique)
    n_val = max(1, int(len(unique) * args.val_ratio)) if len(unique) > 1 else 0
    val, train = unique[:n_val], unique[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        out = args.out_dir / name
        with out.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"==> Wrote {len(rows):>6} rows -> {out}")

    print(f"==> Sources used: {', '.join(used) if used else 'none'}")
    if skipped:
        print(f"==> Skipped: {', '.join(skipped)}")
    print(f"==> Collected {len(all_records)}, deduped {dup_removed}, "
          f"final {len(unique)} (train {len(train)}, val {len(val)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

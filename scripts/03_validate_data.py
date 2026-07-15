#!/usr/bin/env python3
"""Validate an Alpaca-format JSONL file: schema, duplicates, and length stats.

Checks performed:
  * every line is valid JSON with string instruction/input/output
  * `instruction` and `output` are non-empty
  * reports exact-duplicate (instruction+input+output) count
  * prints length distribution (chars) to help set max_seq_len

Exit code is non-zero if any hard schema error is found.

Usage:
    python scripts/03_validate_data.py --in data/processed/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

REQUIRED = ("instruction", "input", "output")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--max-empty-input-ok", action="store_true", default=True,
                    help="allow empty 'input' (normal for Alpaca)")
    args = ap.parse_args()

    errors: list[str] = []
    seen: set[str] = set()
    duplicates = 0
    lengths: list[int] = []
    n = 0

    with args.inp.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {i}: invalid JSON ({exc})")
                continue
            for key in REQUIRED:
                if key not in rec:
                    errors.append(f"line {i}: missing key '{key}'")
                elif not isinstance(rec[key], str):
                    errors.append(f"line {i}: key '{key}' is not a string")
            if isinstance(rec.get("instruction"), str) and not rec["instruction"].strip():
                errors.append(f"line {i}: empty 'instruction'")
            if isinstance(rec.get("output"), str) and not rec["output"].strip():
                errors.append(f"line {i}: empty 'output'")

            fingerprint = json.dumps(
                {k: rec.get(k, "") for k in REQUIRED}, sort_keys=True)
            if fingerprint in seen:
                duplicates += 1
            else:
                seen.add(fingerprint)

            lengths.append(sum(len(str(rec.get(k, ""))) for k in REQUIRED))

    print(f"File: {args.inp}")
    print(f"Records: {n}")
    print(f"Exact duplicates: {duplicates}")
    if lengths:
        lengths.sort()
        p95 = lengths[int(len(lengths) * 0.95) - 1]
        print("Char length - "
              f"min={min(lengths)} "
              f"mean={statistics.mean(lengths):.0f} "
              f"p95={p95} "
              f"max={max(lengths)}")

    if errors:
        print(f"\nFOUND {len(errors)} SCHEMA ERROR(S):")
        for e in errors[:50]:
            print("  -", e)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more")
        raise SystemExit(1)

    print("\nOK: schema valid.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Convert raw source data into Alpaca-format JSONL and split into train/val.

Supported inputs (auto-detected by extension):
  * .jsonl / .json - records already containing instruction/input/output,
                      OR arbitrary keys mapped via --instruction-key etc.
  * .csv - columns mapped via --instruction-key/--input-key/--output-key
  * .txt - one "prompt<TAB>response" pair per line

Output: two files, train.jsonl and val.jsonl, each line:
    {"instruction": "...", "input": "...", "output": "..."}

Usage:
    python scripts/02_convert_to_alpaca.py \
        --in data/raw/mydata.csv \
        --out-dir data/processed \
        --instruction-key question --output-key answer \
        --val-ratio 0.1
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Iterator


def _iter_records(path: Path) -> Iterator[dict]:
    # utf-8-sig transparently strips a leading BOM if present (common on
    # files exported from Windows/Excel) while still reading plain UTF-8.
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data = [data]
        yield from data
    elif suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            yield from csv.DictReader(fh)
    elif suffix == ".txt":
        with path.open(encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    raise ValueError(
                        f"TXT line not in 'prompt<TAB>response' form: {line!r}")
                yield {"instruction": parts[0], "input": "", "output": parts[1]}
    else:
        raise ValueError(f"Unsupported input extension: {suffix}")


def _to_alpaca(rec: dict, ik: str, ink: str, ok: str) -> dict | None:
    instruction = str(rec.get(ik, "")).strip()
    output = str(rec.get(ok, "")).strip()
    inp = str(rec.get(ink, "")).strip() if ink else ""
    if not instruction or not output:
        return None
    return {"instruction": instruction, "input": inp, "output": output}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--instruction-key", default="instruction")
    ap.add_argument("--input-key", default="input")
    ap.add_argument("--output-key", default="output")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = []
    skipped = 0
    for rec in _iter_records(args.inp):
        alpaca = _to_alpaca(rec, args.instruction_key,
                            args.input_key, args.output_key)
        if alpaca is None:
            skipped += 1
        else:
            records.append(alpaca)

    if not records:
        raise SystemExit("No valid records produced - check your key mappings.")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n_val = max(1, int(len(records) * args.val_ratio))
    val, train = records[:n_val], records[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        out = args.out_dir / name
        with out.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):>6} rows -> {out}")

    print(f"Skipped {skipped} record(s) missing instruction/output.")


if __name__ == "__main__":
    main()

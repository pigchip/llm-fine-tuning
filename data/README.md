# Data Directory

This project trains on **Alpaca-format JSONL**. Each line is one example:

```json
{"instruction": "Summarize the ticket.", "input": "Server down since 2am...", "output": "..."}
```

* `instruction` - the task/question (**required**, non-empty)
* `input` - optional extra context (may be `""`)
* `output` - the target response (**required**, non-empty)

## Layout

| Path | Purpose |
|------|---------|
| `raw/` | Drop your original source files here (CSV, JSON, JSONL, TXT). Git-ignored. |
| `processed/` | Generated `train.jsonl` and `val.jsonl`. Git-ignored. |

## Getting data ready

**Option A - no data yet (smoke test the pipeline):**
```bash
python scripts/01_generate_sample_data.py --n 2000 --out data/processed/train.jsonl
python scripts/01_generate_sample_data.py --n 200  --out data/processed/val.jsonl --seed 7
```

**Option B - convert your own raw data:**
```bash
python scripts/02_convert_to_alpaca.py \
    --in data/raw/tickets.csv \
    --out-dir data/processed \
    --instruction-key question --input-key context --output-key answer \
    --val-ratio 0.1
```

**Always validate before training:**
```bash
python scripts/03_validate_data.py --in data/processed/train.jsonl
python scripts/03_validate_data.py --in data/processed/val.jsonl
```

## Recommended dataset size

**5,000 - 30,000** high-quality, deduplicated examples. Quality and diversity
matter more than raw count. Use the validator's p95 char length to pick
`cutoff_len` in the training configs.

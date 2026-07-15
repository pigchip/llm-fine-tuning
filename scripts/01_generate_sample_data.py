#!/usr/bin/env python3
"""Generate synthetic Alpaca-format instruction data for smoke-testing the pipeline.

Produces JSONL where each line is:
    {"instruction": "...", "input": "...", "output": "..."}

This is NOT a substitute for real domain data - it exists so the full
train -> eval -> export pipeline can be validated end-to-end before real
data is available. Replace with `02_convert_to_alpaca.py` output for real runs.

Usage:
    python scripts/01_generate_sample_data.py --n 2000 \
        --out data/processed/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# A tiny "domain" (IT/DevOps helpdesk) used purely to produce varied,
# well-formed examples. Swap for your own seeds if you like.
_TOPICS = [
    ("reset a user's Active Directory password",
     "Use the Reset-ADAccountPassword cmdlet with the target SamAccountName, "
     "then require a change at next logon."),
    ("explain what a Kubernetes readiness probe does",
     "A readiness probe tells Kubernetes when a container is ready to accept "
     "traffic; failing probes remove the pod from Service endpoints."),
    ("write a bash one-liner to find the 5 largest files in /var/log",
     "du -ah /var/log | sort -rh | head -n 5"),
    ("describe the difference between TCP and UDP",
     "TCP is connection-oriented and reliable with ordering and retransmission; "
     "UDP is connectionless, lower-latency, and does not guarantee delivery."),
    ("summarize how to rotate an expired TLS certificate on nginx",
     "Obtain a new cert, replace the ssl_certificate and ssl_certificate_key "
     "files, validate with nginx -t, then reload nginx."),
    ("explain the purpose of a database index",
     "An index speeds up read queries by maintaining a sorted structure over "
     "columns, at the cost of extra storage and slower writes."),
    ("give the git command to discard local uncommitted changes to a file",
     "git checkout -- <file>  (or git restore <file> on newer Git)."),
    ("what does the HTTP 429 status code mean",
     "429 Too Many Requests means the client has sent too many requests in a "
     "given time window and is being rate-limited."),
]

_INSTRUCTION_TEMPLATES = [
    "How do I {t}?",
    "Please {t}.",
    "Can you {t}?",
    "As an IT assistant, {t}.",
    "I need help: {t}.",
]

# ~30% of examples include an `input` field to exercise both code paths.
_INPUT_SNIPPETS = [
    "", "", "",
    "Environment: Windows Server 2022.",
    "Context: production cluster, be careful.",
    "The user is a non-admin.",
]


def _make_example(rng: random.Random) -> dict:
    topic, answer = rng.choice(_TOPICS)
    instruction = rng.choice(_INSTRUCTION_TEMPLATES).format(t=topic)
    inp = rng.choice(_INPUT_SNIPPETS)
    return {"instruction": instruction, "input": inp, "output": answer}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000, help="number of examples")
    ap.add_argument("--out", type=Path,
                    default=Path("data/processed/train.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", encoding="utf-8") as fh:
        for _ in range(args.n):
            fh.write(json.dumps(_make_example(rng), ensure_ascii=False) + "\n")

    print(f"Wrote {args.n} synthetic examples -> {args.out}")


if __name__ == "__main__":
    main()

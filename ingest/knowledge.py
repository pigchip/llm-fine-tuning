from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections.abc import Callable, Iterable
from typing import Any

from ingest.schema import Document


def build_prompt(doc_text: str, title: str, n_pairs: int) -> str:
    return (
        "You are creating instruction-tuning data from a source document.\n\n"
        f"Document title: {title or 'Untitled'}\n\n"
        "Read the document text below and produce exactly "
        f"{n_pairs} high-quality question and answer pairs about it.\n"
        "Each pair must teach a useful concept, process, decision, or fact from "
        "the text. Ground every answer in the document text. Cover different "
        "parts of the document and keep every pair distinct (no duplicates or "
        "near-duplicates). Avoid trivia, guessing, outside knowledge, and "
        "questions that cannot be answered from the document.\n"
        f"Do not stop early: the JSON array MUST contain {n_pairs} objects.\n\n"
        "Return STRICT JSON only, with no prose and no code fences. The JSON "
        "must be an array of objects in exactly this shape:\n"
        '[{"instruction": "...", "input": "", "output": "..."}]\n\n'
        "Document text:\n"
        f"{doc_text}"
    )


def run_copilot(
    prompt: str,
    copilot_bin: str = "copilot",
    model: str = "",
    timeout: int = 180,
) -> str:
    cmd = shlex.split(copilot_bin) + [
        "-p", prompt, "-s", "--no-color", "--allow-all-tools", "--no-ask-user",
    ]
    if model:
        cmd += ["--model", model]
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Copilot CLI call timed out after {timeout} seconds.") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Copilot CLI binary '{copilot_bin}' was not found.") from exc
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        if detail:
            detail = f": {detail[:300]}"
        raise RuntimeError(
            f"Copilot CLI exited with status {res.returncode}{detail}")
    return res.stdout


def extract_json_array(text: str) -> list[dict]:
    for candidate in _array_candidates(text or ""):
        parsed = _loads_array(candidate)
        if parsed is not None:
            return parsed
    return []


def _chunk_text(text: str, chunk_chars: int) -> list[str]:
    """Split text into <= chunk_chars segments on paragraph boundaries."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) > chunk_chars:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, size = [], 0
            for j in range(0, len(para), chunk_chars):
                chunks.append(para[j:j + chunk_chars])
            continue
        if size + len(para) + 2 > chunk_chars and buf:
            chunks.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(para)
        size += len(para) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def pairs_from_document(
    doc: Document,
    n_pairs: int = 3,
    copilot_bin: str = "copilot",
    model: str = "",
    timeout: int = 180,
    max_chars: int = 12000,
    chunk_chars: int = 4000,
    max_chunks: int = 8,
) -> list[dict]:
    try:
        doc_text = (doc.content or "")[:max_chars]
        chunks = _chunk_text(doc_text, chunk_chars) or [doc_text]
        if len(chunks) > max_chunks:
            chunks = chunks[:max_chunks]
        n_chunks = len(chunks)
        records: list[dict] = []
        seen: set = set()
        for idx, chunk in enumerate(chunks):
            if len(records) >= n_pairs:
                break
            remaining = n_pairs - len(records)
            remaining_chunks = n_chunks - idx
            want = max(1, -(-remaining // remaining_chunks))  # ceil division
            prompt = build_prompt(chunk, doc.title, want)
            raw = run_copilot(prompt, copilot_bin, model, timeout)
            for pair in extract_json_array(raw):
                instruction = str(pair.get("instruction", "")).strip()
                output = str(pair.get("output", "")).strip()
                if not instruction or not output:
                    continue
                key = (instruction, output)
                if key in seen:
                    continue
                seen.add(key)
                records.append({
                    "instruction": instruction,
                    "input": str(pair.get("input", "")),
                    "output": output,
                    "meta": {
                        "source": doc.source,
                        "title": doc.title,
                        "url": doc.url,
                    },
                })
                if len(records) >= n_pairs:
                    break
        return records[:n_pairs]
    except Exception as exc:
        title = getattr(doc, "title", "") or getattr(doc, "source", "document")
        print(f"WARNING: knowledge extraction skipped for {title}: {exc}")
        return []


def extract_pairs(
    docs: Iterable[Document],
    per_doc: int = 3,
    limit: int = 0,
    copilot_bin: str = "copilot",
    model: str = "",
    timeout: int = 180,
    progress: Callable[[int, int, int], Any] | None = None,
) -> list[dict]:
    selected = list(docs)
    if limit:
        selected = selected[:limit]
    total = len(selected)
    all_pairs: list[dict] = []
    for i, doc in enumerate(selected, 1):
        title = doc.title or doc.source or "document"
        print(f"==> Knowledge doc {i}/{total}: {title}", flush=True)
        pairs = pairs_from_document(doc, per_doc, copilot_bin, model, timeout)
        all_pairs.extend(pairs)
        print(f"[{i}/{total}] {title} -> {len(pairs)} pairs")
        if progress:
            progress(i, total, len(pairs))
    return all_pairs


def _loads_array(candidate: str) -> list[dict] | None:
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    if isinstance(data, list) and all(isinstance(item, dict) for item in data):
        return data
    return None


def _array_candidates(text: str) -> Iterable[str]:
    stripped = text.strip()
    if stripped:
        yield stripped
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL):
        fenced = match.group(1).strip()
        if fenced:
            yield fenced
    yield from _balanced_arrays(text)


def _balanced_arrays(text: str) -> Iterable[str]:
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start : i + 1]
                start = -1

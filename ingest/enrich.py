from __future__ import annotations

import re

from ingest.schema import Document

CODE_TYPES = {"code", "python", "javascript", "typescript", "go", "java", "c", "cpp", "csharp", "sql"}
NAV_TERMS = {
    "home",
    "menu",
    "navigation",
    "skip to content",
    "previous",
    "next",
    "login",
    "sign in",
}


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _looks_like_nav(text: str) -> bool:
    normalized = text.strip().lower()
    if not normalized:
        return True
    words = re.findall(r"[a-z0-9]+", normalized)
    if not words:
        return True
    # Navigation chrome is short; a long document is genuine content, never nav.
    if len(words) >= 80:
        return False
    word_set = set(words)
    nav_hits = 0
    for term in NAV_TERMS:
        # Multi-word terms match as a phrase; single words match whole tokens
        # (so "next" does not falsely hit inside "context").
        if " " in term:
            if term in normalized:
                nav_hits += 1
        elif term in word_set:
            nav_hits += 1
    return nav_hits >= 3


def dedupe(docs: list[Document]) -> list[Document]:
    seen = set()
    result = []
    for doc in docs:
        digest = doc.content_hash()
        if digest in seen:
            continue
        seen.add(digest)
        result.append(doc)
    return result


def strip_boilerplate(docs: list[Document]) -> list[Document]:
    result = []
    for doc in docs:
        content = _collapse_whitespace(doc.content)
        if len(content) < 40 or _looks_like_nav(content):
            continue
        doc.content = content
        result.append(doc)
    return result


def detect_language(doc: Document) -> Document:
    if doc.type.lower() in CODE_TYPES:
        return doc
    try:
        from langdetect import detect
    except ImportError:
        return doc

    try:
        doc.language = detect(doc.content)
    except Exception:
        return doc
    return doc


def extract_code_blocks(text: str) -> list[str]:
    return re.findall(r"```(?:[^\n`]*)\n(.*?)```", text, flags=re.DOTALL)


def extract_tables(text: str) -> list[str]:
    tables = []
    current = []
    for line in text.splitlines():
        if "|" in line:
            current.append(line)
        elif current:
            if len(current) >= 2:
                tables.append("\n".join(current))
            current = []
    if len(current) >= 2:
        tables.append("\n".join(current))
    return tables


def enrich(docs: list[Document], do_language: bool = True) -> list[Document]:
    enriched = strip_boilerplate(dedupe(docs))
    for doc in enriched:
        if do_language:
            detect_language(doc)
        code_blocks = extract_code_blocks(doc.content)
        tables = extract_tables(doc.content)
        doc.metadata.update(
            {
                "word_count": len(re.findall(r"\S+", doc.content)),
                "has_code": bool(code_blocks),
                "code_block_count": len(code_blocks),
                "table_count": len(tables),
            }
        )
    return enriched

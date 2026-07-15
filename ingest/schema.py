from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any


def _normalize_content(content: str) -> str:
    return re.sub(r"\s+", " ", content.strip().lower())


def new_id(*parts: Any) -> str:
    value = "\x1f".join("" if part is None else str(part) for part in parts)
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


@dataclass
class Document:
    id: str
    source: str
    source_type: str
    path: str = ""
    project: str = ""
    repository: str = ""
    title: str = ""
    type: str = ""
    language: str = ""
    url: str = ""
    commit: str = ""
    metadata: dict = field(default_factory=dict)
    content: str = ""

    def content_hash(self) -> str:
        normalized = _normalize_content(self.content)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_alpaca(self) -> dict:
        data = self.to_dict()
        content = data.pop("content")
        metadata = data.pop("metadata") or {}
        meta = {**data, **metadata}
        return {
            "instruction": self.title or "Document",
            "input": "",
            "output": content,
            "meta": meta,
        }

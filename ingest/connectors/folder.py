from __future__ import annotations

import os
import re
from pathlib import Path

from ingest.base import SourceConnector
from ingest.parsers.code import is_code, parse_code_file
from ingest.parsers.documents import is_supported, parse_file
from ingest.registry import register
from ingest.schema import Document


NOISE_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".idea",
    ".mypy_cache",
    "target",
}


def safe_slug(value: str, default: str = "source") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return slug or default


def documents_from_dir(root, source, source_type, base_dir=None) -> list[Document]:
    root_path = Path(root)
    effective_base = Path(base_dir) if base_dir is not None else root_path
    documents: list[Document] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(name for name in dirnames if name not in NOISE_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if is_code(path):
                documents.extend(
                    parse_code_file(
                        path,
                        source=str(source),
                        source_type=source_type,
                        base_dir=effective_base,
                    )
                )
            elif is_supported(path):
                documents.extend(
                    parse_file(
                        path,
                        source=str(source),
                        source_type=source_type,
                        base_dir=effective_base,
                    )
                )
    return documents


@register
class FolderConnector(SourceConnector):
    name = "Local folder"
    source_type = "folder"
    enabled = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.path = Path(kwargs.get("path", ""))

    def extract(self) -> list[Document]:
        if not self.path.is_dir():
            raise ValueError(f"Folder path does not exist or is not a directory: {self.path}")
        return documents_from_dir(
            self.path,
            source=str(self.path),
            source_type=self.source_type,
            base_dir=self.path,
        )

    def output_slug(self) -> str:
        return safe_slug(self.path.name or "folder", default="folder")

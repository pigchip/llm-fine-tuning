from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ingest.base import SourceConnector
from ingest.connectors.folder import safe_slug
from ingest.parsers.code import is_code, parse_code_file
from ingest.parsers.documents import is_supported, parse_file
from ingest.registry import register
from ingest.schema import Document


@register
class FilesConnector(SourceConnector):
    name = "Files (drag and drop)"
    source_type = "files"
    enabled = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.files = [Path(path) for path in kwargs.get("files", [])]

    def extract(self) -> list[Document]:
        documents: list[Document] = []
        for path in self.files:
            if not path.is_file():
                continue
            source = path.name
            if is_code(path):
                documents.extend(parse_code_file(path, source=source, source_type=self.source_type))
            elif is_supported(path):
                documents.extend(parse_file(path, source=source, source_type=self.source_type))
        return documents

    def output_slug(self) -> str:
        if len(self.files) == 1:
            return safe_slug(self.files[0].stem, default="file")
        return f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

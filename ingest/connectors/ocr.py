from __future__ import annotations

from ingest.base import SourceConnector
from ingest.registry import register


@register
class OcrConnector(SourceConnector):
    """Image text extraction via Pillow + an OCR engine."""

    name = "Images / OCR"
    source_type = "ocr"
    enabled = False
    coming_soon = True

    def scan(self) -> list:
        raise NotImplementedError("The Images / OCR connector is coming soon and is not enabled yet.")

    def extract(self) -> list:
        raise NotImplementedError("The Images / OCR connector is coming soon and is not enabled yet.")

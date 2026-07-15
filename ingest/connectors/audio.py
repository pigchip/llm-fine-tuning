from __future__ import annotations

from ingest.base import SourceConnector
from ingest.registry import register


@register
class AudioConnector(SourceConnector):
    """Audio transcription via Whisper."""

    name = "Audio (Whisper)"
    source_type = "audio"
    enabled = False
    coming_soon = True

    def scan(self) -> list:
        raise NotImplementedError("The Audio (Whisper) connector is coming soon and is not enabled yet.")

    def extract(self) -> list:
        raise NotImplementedError("The Audio (Whisper) connector is coming soon and is not enabled yet.")

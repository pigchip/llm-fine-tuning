from __future__ import annotations

from ingest.base import SourceConnector
from ingest.registry import register


@register
class TreeSitterConnector(SourceConnector):
    """Precise code structure parsing for functions, classes, and symbols via tree-sitter."""

    name = "Code (tree-sitter)"
    source_type = "treesitter"
    enabled = False
    coming_soon = True

    def scan(self) -> list:
        raise NotImplementedError("The Code (tree-sitter) connector is coming soon and is not enabled yet.")

    def extract(self) -> list:
        raise NotImplementedError("The Code (tree-sitter) connector is coming soon and is not enabled yet.")

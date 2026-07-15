from __future__ import annotations

from ingest.base import SourceConnector
from ingest.registry import register


@register
class PlaywrightWebConnector(SourceConnector):
    """JS-rendered site crawling via Playwright, complementing the Scrapy website connector."""

    name = "Website (Playwright)"
    source_type = "playwright_web"
    enabled = False
    coming_soon = True

    def scan(self) -> list:
        raise NotImplementedError("The Website (Playwright) connector is coming soon and is not enabled yet.")

    def extract(self) -> list:
        raise NotImplementedError("The Website (Playwright) connector is coming soon and is not enabled yet.")

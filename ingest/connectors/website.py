from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from ingest.base import SourceConnector
from ingest.connectors.folder import safe_slug
from ingest.registry import register
from ingest.schema import Document, new_id

REPO_ROOT = Path(__file__).resolve().parents[2]


def _domain(url: str) -> str:
    parsed = urlparse(url if "://" in url else "http://" + url)
    netloc = parsed.netloc.split("@")[-1]
    return safe_slug(netloc, default="website")


@register
class WebsiteConnector(SourceConnector):
    name = "Website (Scrapy)"
    source_type = "website"
    enabled = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.url = str(kwargs.get("url", ""))
        self.max_pages = int(kwargs.get("max_pages", 20))
        self.depth = int(kwargs.get("depth", 2))
        self.follow = bool(kwargs.get("follow", True))

    def _command(self) -> list[str]:
        command = [
            sys.executable,
            "scripts/04_scrape_url.py",
            "--url",
            self.url,
            "--max-pages",
            str(self.max_pages),
            "--depth",
            str(self.depth),
        ]
        if self.follow:
            command.append("--follow")
        return command

    def extract(self) -> list[Document]:
        subprocess.run(self._command(), cwd=REPO_ROOT, check=True)
        domain = _domain(self.url)
        scrape_dir = REPO_ROOT / "data" / "raw" / "scraped" / domain
        files = sorted(scrape_dir.glob("scrape_*.jsonl"), key=lambda path: path.stat().st_mtime)
        if not files:
            raise RuntimeError(f"Website scraper produced no scrape file for {self.url}")

        # Read every scrape file for this domain so a resumed crawl accumulates
        # instead of only exposing the latest run's new pages. Deduplicate by
        # content id so repeated sections are not stored twice.
        documents: list[Document] = []
        seen: set[str] = set()
        for scrape_file in files:
            with scrape_file.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    meta = item.get("meta") or {}
                    page_url = meta.get("url", "")
                    content = item.get("output", "")
                    doc_id = new_id(self.url, page_url, content)
                    if doc_id in seen:
                        continue
                    seen.add(doc_id)
                    documents.append(
                        Document(
                            id=doc_id,
                            source=self.url,
                            source_type=self.source_type,
                            title=item.get("instruction", ""),
                            type="html",
                            url=page_url,
                            metadata=meta,
                            content=content,
                        )
                    )
        return documents

    def output_slug(self) -> str:
        return _domain(self.url)

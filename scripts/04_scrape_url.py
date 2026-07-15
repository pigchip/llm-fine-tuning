#!/usr/bin/env python3
"""04_scrape_url.py - Crawl a URL with Scrapy and store Alpaca-format JSONL.

Everything scraped is organised under a folder named after the URL's base
domain, so repeated scrapes accumulate together:

    data/raw/scraped/<domain>/scrape_<timestamp>.jsonl

Each record is Alpaca-shaped (instruction / input / output) so it can be fed
straight into scripts/02_convert_to_alpaca.py and scripts/03_validate_data.py:

    {"instruction": "<section heading or page title>",
     "input": "",
     "output": "<section body text>",
     "meta": {"url": "...", "title": "..."}}

Usage:
    python scripts/04_scrape_url.py --url https://example.com \
        --max-pages 20 --follow --same-domain
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

SCRAPED_ROOT = Path("data/raw/scraped")

_MIN_OUTPUT_CHARS = 40  # skip trivially short sections


def domain_slug(url: str) -> str:
    """Folder-safe base-domain name derived from a URL."""
    netloc = urlparse(url).netloc or urlparse("http://" + url).netloc
    netloc = netloc.split("@")[-1]  # drop any user:pass@
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", netloc).strip("._-")
    return slug or "unknown"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def build_spider(start_url: str, follow: bool, same_domain: bool):
    """Build a Scrapy Spider class bound to the given start URL."""
    import scrapy  # imported lazily so the module errors only when actually run

    parsed = urlparse(start_url if "://" in start_url else "http://" + start_url)
    allowed = [parsed.netloc] if same_domain and parsed.netloc else []

    class PageSpider(scrapy.Spider):
        name = "page_spider"
        start_urls = [start_url if "://" in start_url else "http://" + start_url]
        allowed_domains = allowed

        def parse(self, response):
            ctype = response.headers.get("Content-Type", b"").decode("latin-1")
            if "html" not in ctype.lower():
                return

            title = _clean(response.css("title::text").get() or "")
            nodes = response.xpath(
                "//h1|//h2|//h3|//h4|//p|//li|//article|//main")
            heading = title or response.url
            buffer: list[str] = []
            emitted = 0

            def flush():
                nonlocal buffer, emitted
                body = _clean(" ".join(buffer))
                buffer = []
                if len(body) >= _MIN_OUTPUT_CHARS:
                    emitted += 1
                    return {
                        "instruction": heading or title or "Web page section",
                        "input": "",
                        "output": body,
                        "meta": {"url": response.url, "title": title},
                    }
                return None

            for node in nodes:
                tag = getattr(node.root, "tag", "")
                text = _clean(" ".join(node.css("::text").getall()))
                if not text:
                    continue
                if tag in ("h1", "h2", "h3", "h4"):
                    item = flush()
                    if item:
                        yield item
                    heading = text
                else:
                    buffer.append(text)

            item = flush()
            if item:
                yield item
            if emitted == 0 and title:
                # page with no usable sections: keep the title as a stub record
                whole = _clean(" ".join(response.css("::text").getall()))
                if len(whole) >= _MIN_OUTPUT_CHARS:
                    yield {"instruction": title, "input": "",
                           "output": whole[:4000],
                           "meta": {"url": response.url, "title": title}}

            if follow:
                for href in response.css("a::attr(href)").getall():
                    if not href:
                        continue
                    cleaned = href.strip()
                    lowered = cleaned.lower()
                    if not cleaned or lowered.startswith((
                            "javascript:", "mailto:", "tel:", "data:",
                            "ftp:", "file:", "#")):
                        continue
                    try:
                        yield response.follow(cleaned, callback=self.parse)
                    except ValueError:
                        # skip malformed or unsupported-scheme URLs
                        continue

    return PageSpider


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="URL to start scraping from")
    ap.add_argument("--out-root", type=Path, default=SCRAPED_ROOT,
                    help="root folder for scraped domains")
    ap.add_argument("--max-pages", type=int, default=20,
                    help="stop after this many pages (0 = unlimited)")
    ap.add_argument("--depth", type=int, default=2,
                    help="max link-follow depth (0 = only the start URL)")
    ap.add_argument("--follow", action="store_true",
                    help="follow links found on the page")
    ap.add_argument("--same-domain", action="store_true", default=True,
                    help="restrict crawling to the start URL's domain")
    ap.add_argument("--time-limit", type=int, default=300,
                    help="seconds before stopping when unlimited (max-pages 0); "
                         "0 disables the time limit")
    ap.add_argument("--user-agent",
                    default="agent-train-scraper/1.0 (+https://example.local)")
    args = ap.parse_args()

    try:
        from scrapy.crawler import CrawlerProcess
    except ImportError:
        print("ERROR: Scrapy is not installed. Run: pip install scrapy",
              file=sys.stderr)
        return 2

    slug = domain_slug(args.url)
    out_dir = args.out_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"scrape_{stamp}.jsonl"
    job_dir = out_dir / ".jobdir"
    resuming = job_dir.exists() and any(job_dir.iterdir())

    print(f"==> Scraping {args.url}")
    print(f"==> Base domain folder: {out_dir}")
    print(f"==> Writing: {out_file}")
    if resuming:
        print("==> Resuming previous crawl (continuing with the pending URLs).")

    settings = {
        "USER_AGENT": args.user_agent,
        "ROBOTSTXT_OBEY": True,
        "DEPTH_LIMIT": max(args.depth, 0),
        "LOG_LEVEL": "INFO",
        "AUTOTHROTTLE_ENABLED": True,
        "CONCURRENT_REQUESTS": 8,
        "FEED_EXPORT_ENCODING": "utf-8",
        # Persist the request queue + dupefilter so re-running the same URL
        # continues with the URLs that were not visited yet (resume).
        "JOBDIR": str(job_dir),
        "FEEDS": {
            str(out_file): {"format": "jsonlines", "overwrite": True},
        },
    }
    if args.max_pages and args.max_pages > 0:
        settings["CLOSESPIDER_PAGECOUNT"] = args.max_pages
    elif args.time_limit and args.time_limit > 0:
        # Unlimited mode: stop after the time limit so it cannot run forever.
        settings["CLOSESPIDER_TIMEOUT"] = args.time_limit
        print(f"==> Unlimited mode: will stop after {args.time_limit}s. "
              "Re-run the same URL to continue.")

    process = CrawlerProcess(settings)
    process.crawl(build_spider(args.url, args.follow, args.same_domain))
    process.start()  # blocks until crawling is finished

    if out_file.exists():
        n = sum(1 for _ in out_file.open(encoding="utf-8"))
        print(f"==> Done. {n} record(s) -> {out_file}")
    else:
        print("==> Done, but no records were written (nothing extractable?).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

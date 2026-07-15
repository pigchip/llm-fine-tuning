"""smart.py - CLI-driven crawl configuration for the website connector.

Given a URL, fetch a lightweight snapshot of the homepage (title, link count,
sample internal paths, sample headings) and ask the Copilot CLI to suggest a
sensible crawl configuration: max_pages, depth, follow. The suggestion is
returned together with a short human-readable rationale so the UI can prefill
the widgets and explain the choice.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from ingest import knowledge

_UA = "agent-train-scraper/1.0 (+https://example.local)"

# Widget bounds (keep in sync with the Website section number inputs).
MAX_PAGES_MIN, MAX_PAGES_MAX = 1, 10000
DEPTH_MIN, DEPTH_MAX = 0, 25


def _clamp(value, low, high, default):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _fetch_snapshot(url: str, timeout: int = 15, max_bytes: int = 400000) -> dict:
    """Fetch the homepage and extract a compact structural summary."""
    if "://" not in url:
        url = "http://" + url
    parsed = urlparse(url)
    host = parsed.netloc

    snapshot = {
        "url": url,
        "host": host,
        "title": "",
        "reachable": False,
        "internal_links": 0,
        "external_links": 0,
        "sample_paths": [],
        "sample_headings": [],
        "error": "",
    }

    try:
        req = Request(url, headers={"User-Agent": _UA})
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes)
        html = raw.decode("utf-8", errors="replace")
    except Exception as exc:  # network / TLS / parse errors are non-fatal
        snapshot["error"] = str(exc)
        return snapshot

    snapshot["reachable"] = True

    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if m:
        snapshot["title"] = re.sub(r"\s+", " ", m.group(1)).strip()[:200]

    headings = re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", html, re.IGNORECASE | re.DOTALL)
    clean_headings = []
    for h in headings:
        text = re.sub(r"<[^>]+>", " ", h)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            clean_headings.append(text[:120])
        if len(clean_headings) >= 12:
            break
    snapshot["sample_headings"] = clean_headings

    hrefs = re.findall(r"href=[\"']([^\"'#]+)[\"']", html, re.IGNORECASE)
    internal_paths: list[str] = []
    external = 0
    for href in hrefs:
        if href.startswith(("mailto:", "tel:", "javascript:")):
            continue
        absolute = urljoin(url, href)
        link_host = urlparse(absolute).netloc
        if link_host and link_host == host:
            path = urlparse(absolute).path or "/"
            if path not in internal_paths:
                internal_paths.append(path)
        elif link_host:
            external += 1

    snapshot["internal_links"] = len(internal_paths)
    snapshot["external_links"] = external
    snapshot["sample_paths"] = internal_paths[:25]
    return snapshot


def _build_prompt(snapshot: dict) -> str:
    return (
        "You are configuring a polite web crawler for a documentation/knowledge "
        "ingestion tool. Based on the site snapshot below, choose crawl settings.\n\n"
        "Return ONLY a JSON array with exactly one object, no prose, shaped like:\n"
        '[{"max_pages": <int 1-10000>, "depth": <int 0-25>, '
        '"follow": <true|false>, "reason": "<one short sentence>"}]\n\n'
        "Guidance: pick max_pages proportional to how many internal pages the site "
        "seems to have (small sites 10-30, medium 40-150, large docs 200+). Use "
        "depth 1 for flat sites, 2-3 for nested docs. Set follow=false only if the "
        "start page already contains all useful content.\n\n"
        f"Site snapshot:\n{json.dumps(snapshot, ensure_ascii=False, indent=2)}\n"
    )


def suggest_website_config(
    url: str,
    copilot_bin: str = "copilot",
    model: str = "",
    timeout: int = 120,
) -> dict:
    """Analyze `url` and return a suggested crawl config.

    Returns a dict: {max_pages, depth, follow, reason, analysis}. Raises
    RuntimeError if the Copilot CLI fails or returns nothing usable.
    """
    snapshot = _fetch_snapshot(url)
    prompt = _build_prompt(snapshot)
    raw = knowledge.run_copilot(prompt, copilot_bin=copilot_bin, model=model, timeout=timeout)
    items = knowledge.extract_json_array(raw)
    if not items or not isinstance(items[0], dict):
        raise RuntimeError(
            "The Copilot CLI did not return a usable configuration. Try again "
            "or set the values manually.")

    cfg = items[0]
    max_pages = _clamp(cfg.get("max_pages"), MAX_PAGES_MIN, MAX_PAGES_MAX, 20)
    depth = _clamp(cfg.get("depth"), DEPTH_MIN, DEPTH_MAX, 2)
    follow = cfg.get("follow", True)
    if isinstance(follow, str):
        follow = follow.strip().lower() in {"true", "yes", "1"}
    reason = str(cfg.get("reason", "")).strip() or "Suggested by Copilot analysis."

    return {
        "max_pages": max_pages,
        "depth": depth,
        "follow": bool(follow),
        "reason": reason[:400],
        "analysis": snapshot,
    }

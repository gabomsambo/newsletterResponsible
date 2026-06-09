#!/usr/bin/env python3
"""Multi-source Responsible AI news pipeline with tiered registry, keyword
filtering, per-source caps, URL canonicalization, and fuzzy title dedup.
"""

import argparse
import calendar
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl, quote_plus, urlencode, urlparse, urlunparse

import feedparser
import requests
import yaml
from bs4 import BeautifulSoup
from googlenewsdecoder import gnewsdecoder
from rapidfuzz import fuzz

DEFAULT_QUERY = "responsible AI OR AI ethics OR AI governance OR AI safety"

PROJECT_ROOT = Path(__file__).parent
REGISTRY_FILE = PROJECT_ROOT / "sources.yaml"

PREVIEW_TIMEOUT = 8
TRACKING_PREFIXES = ("utm_",)
TRACKING_PARAMS = {"gclid", "fbclid", "mc_cid", "mc_eid", "ref", "_hsenc", "_hsmi"}


def load_registry() -> dict:
    return yaml.safe_load(REGISTRY_FILE.read_text(encoding="utf-8"))


def _ua() -> str:
    return load_registry()["defaults"]["user_agent"]


def build_url(query: str, lang: str, country: str) -> str:
    q = quote_plus(query)
    return (
        f"https://news.google.com/rss/search?q={q}"
        f"&hl={lang}&gl={country}&ceid={country}:{lang}"
    )


def canonicalize_url(url: str) -> str:
    """Lowercase scheme+host, drop tracking query params, strip trailing slash."""
    if not url:
        return url
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path
    if path.endswith("/") and path != "/":
        path = path[:-1]
    kept = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not any(k.lower().startswith(p) for p in TRACKING_PREFIXES)
        and k.lower() not in TRACKING_PARAMS
    ]
    return urlunparse(
        (scheme, netloc, path, parsed.params, urlencode(kept), parsed.fragment)
    )


def keyword_match(text: str, keywords: list[str]) -> bool:
    text_l = (text or "").lower()
    return any(kw.strip().lower() in text_l for kw in keywords if kw and kw.strip())


def _published_ts(entry) -> int | None:
    """UTC epoch seconds from the entry's date, or None if unparseable.

    feedparser normalizes published_parsed/updated_parsed to UTC struct_time,
    so calendar.timegm gives the correct epoch.
    """
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                return calendar.timegm(parsed)
            except (TypeError, ValueError):
                continue
    return None


def _in_window(ts: int | None, start_ts: float | None, end_ts: float | None) -> bool:
    """Whether an item's timestamp falls in [start_ts, end_ts]. Undated → excluded."""
    if ts is None:
        return False
    if start_ts is not None and ts < start_ts:
        return False
    if end_ts is not None and ts > end_ts:
        return False
    return True


def _entry_to_item(entry, source_cfg: dict) -> dict:
    publisher = ""
    src = getattr(entry, "source", None)
    if isinstance(src, dict):
        publisher = src.get("title", "")
    return {
        "title": entry.get("title", ""),
        "link": entry.get("link", ""),
        "published": entry.get("published", ""),
        "published_ts": _published_ts(entry),
        "source": publisher,
        "summary": entry.get("summary", ""),
        "source_name": source_cfg["name"],
        "source_tier": source_cfg["tier"],
        "default_category": source_cfg.get("default_category"),
    }


def fetch_source(
    source_cfg: dict,
    lang: str,
    country: str,
    query_override: str | None = None,
    ua: str | None = None,
) -> list[dict]:
    """Fetch raw items from one source. No filter, no cap."""
    ua = ua or _ua()
    stype = source_cfg["type"]

    if stype == "feed":
        feed = feedparser.parse(
            source_cfg["url"], request_headers={"User-Agent": ua}
        )
    elif stype == "gnews_site":
        q = f"site:{source_cfg['domain']} {source_cfg.get('query_extra', '')}".strip()
        feed = feedparser.parse(build_url(q, lang, country))
    elif stype == "gnews_query":
        q = query_override or source_cfg.get("query") or DEFAULT_QUERY
        feed = feedparser.parse(build_url(q, lang, country))
    else:
        return []

    return [_entry_to_item(e, source_cfg) for e in feed.entries]


def _interleave_by_source(items: list[dict]) -> list[dict]:
    """Round-robin by source_name so a truncated slice keeps source diversity."""
    from collections import OrderedDict

    buckets: "OrderedDict[str, list[dict]]" = OrderedDict()
    for it in items:
        buckets.setdefault(it.get("source_name", "?"), []).append(it)
    out: list[dict] = []
    while any(buckets.values()):
        for lst in buckets.values():
            if lst:
                out.append(lst.pop(0))
    return out


def fuzzy_dedup(items: list[dict], threshold: int) -> list[dict]:
    """Drop near-duplicate titles. When duplicates fire, keep the lower tier."""
    by_canon: dict[str, dict] = {}
    for it in items:
        canon = canonicalize_url(it.get("link", ""))
        existing = by_canon.get(canon)
        if existing is None or it.get("source_tier", 99) < existing.get(
            "source_tier", 99
        ):
            by_canon[canon] = it
    deduped = list(by_canon.values())

    kept: list[dict] = []
    for it in deduped:
        title = it.get("title", "")
        if not title:
            kept.append(it)
            continue
        dup_idx = None
        for i, k in enumerate(kept):
            if fuzz.token_sort_ratio(title, k.get("title", "")) >= threshold:
                dup_idx = i
                break
        if dup_idx is None:
            kept.append(it)
        elif it.get("source_tier", 99) < kept[dup_idx].get("source_tier", 99):
            kept[dup_idx] = it
    return kept


def fetch_all(
    lang: str,
    country: str,
    *,
    enabled_sources: list[str] | None = None,
    keyword_override: list[str] | None = None,
    query_override: str | None = None,
    tier_filter: int | None = None,
    start_ts: float | None = None,
    end_ts: float | None = None,
    order: str = "diversity",
) -> list[dict]:
    """Main entry: fetch each enabled source, filter then cap, merge, canonicalize, dedup.

    start_ts/end_ts (UTC epoch) bound the publish date; undated items are dropped
    when either bound is set. order: "diversity" (round-robin by source) or
    "newest" (publish-date descending).
    """
    registry = load_registry()
    defaults = registry["defaults"]
    keywords = (
        keyword_override
        if keyword_override is not None
        else defaults.get("global_keywords", [])
    )
    ua = defaults["user_agent"]
    threshold = defaults.get("fuzzy_dedup_threshold", 85)

    all_items: list[dict] = []
    for src in registry["sources"]:
        if enabled_sources is not None and src["name"] not in enabled_sources:
            continue
        if tier_filter is not None and src.get("tier") != tier_filter:
            continue
        try:
            items = fetch_source(
                src, lang, country, query_override=query_override, ua=ua
            )
        except Exception:
            continue

        if src.get("keyword_filter"):
            items = [
                it
                for it in items
                if keyword_match(
                    (it.get("title", "") + " " + it.get("summary", "")), keywords
                )
            ]
        if start_ts is not None or end_ts is not None:
            items = [
                it for it in items if _in_window(it.get("published_ts"), start_ts, end_ts)
            ]
        items = items[: src.get("max_items", 20)]
        all_items.extend(items)

    for it in all_items:
        it["link"] = canonicalize_url(it.get("link", ""))

    deduped = fuzzy_dedup(all_items, threshold)
    if order == "newest":
        return sorted(deduped, key=lambda it: it.get("published_ts") or 0, reverse=True)
    return _interleave_by_source(deduped)


def _resolve_real_url(url: str) -> str | None:
    """Decode Google News redirects; for direct publisher URLs, return unchanged."""
    if not url:
        return None
    if "news.google.com" not in url:
        return url
    try:
        result = gnewsdecoder(url, interval=1)
        if result.get("status"):
            return result["decoded_url"]
    except Exception:
        return None
    return None


def get_preview(url: str) -> str | None:
    real_url = _resolve_real_url(url)
    if not real_url:
        return None
    try:
        r = requests.get(
            real_url,
            headers={"User-Agent": _ua()},
            timeout=PREVIEW_TIMEOUT,
        )
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    soup = BeautifulSoup(r.text, "lxml")
    for attrs in (
        {"property": "og:description"},
        {"name": "description"},
        {"name": "twitter:description"},
    ):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            content = tag["content"].strip()
            if content:
                return content
    return None


def get_previews(urls: list[str], max_workers: int = 8) -> dict[str, str | None]:
    if not urls:
        return {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(get_preview, urls))
    return dict(zip(urls, results))


def print_human(items: list[dict]) -> None:
    for i, it in enumerate(items, 1):
        tag = f"[{it.get('source_name', '?')} T{it.get('source_tier', '?')}]"
        print(f"{i}. {tag} {it.get('title', '')}")
        meta = " — ".join(x for x in (it.get("source", ""), it.get("published", "")) if x)
        if meta:
            print(f"   {meta}")
        print(f"   {it.get('link', '')}")
        print()


def main() -> int:
    p = argparse.ArgumentParser(
        description="Fetch Responsible AI news from the configured source registry.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--count", type=int, default=20, help="articles returned after dedup")
    p.add_argument("--query", default=DEFAULT_QUERY, help="Google News (default) source query")
    p.add_argument("--lang", default="en", help="language code (en, es, ...)")
    p.add_argument("--country", default="US", help="country code (US, ES, MX, ...)")
    p.add_argument("--source", help="comma-separated source names to enable")
    p.add_argument(
        "--tier", type=int, choices=[1, 2, 3, 4, 5], help="filter to one tier"
    )
    p.add_argument("--keywords", help="comma-separated keyword override")
    p.add_argument(
        "--days", type=int, help="only items published within the last N days"
    )
    p.add_argument(
        "--order",
        choices=["diversity", "newest"],
        default="diversity",
        help="result ordering",
    )
    p.add_argument(
        "--json", dest="json_out", metavar="PATH", help="also write results to JSON"
    )
    p.add_argument("--quiet", action="store_true", help="suppress stdout listing")
    args = p.parse_args()

    enabled = (
        [s.strip() for s in args.source.split(",") if s.strip()]
        if args.source
        else None
    )
    keywords = (
        [k.strip() for k in args.keywords.split(",") if k.strip()]
        if args.keywords
        else None
    )

    start_ts = time.time() - args.days * 86400 if args.days else None

    items = fetch_all(
        args.lang,
        args.country,
        enabled_sources=enabled,
        keyword_override=keywords,
        query_override=args.query,
        tier_filter=args.tier,
        start_ts=start_ts,
        order=args.order,
    )
    items = items[: args.count]

    if not items:
        print("No results.", file=sys.stderr)
        return 1

    if not args.quiet:
        print_human(items)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(items, indent=2, ensure_ascii=False)
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())

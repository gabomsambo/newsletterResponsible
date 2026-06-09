"""LLM analysis layer — turns each article into a structured insight card.

Provider-agnostic via LiteLLM. The active provider/model/key comes from
``llm_config.get_active_config()`` (driven by the ``LLM_PROVIDER`` env var), so
the same code path serves OpenAI, Gemini, and DeepSeek with no edits — only a
different ``.env.local``.
"""

import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import litellm
import yaml
from pydantic import BaseModel, Field, ValidationError

from llm_config import LLMConfig, get_active_config

# drop_params: silently drop provider-unsupported params (e.g. reasoning_effort
#   on providers that don't take it) instead of erroring.
# enable_json_schema_validation: client-side schema validation for providers
#   without native strict-schema support (e.g. DeepSeek JSON mode).
litellm.drop_params = True
litellm.enable_json_schema_validation = True
litellm.suppress_debug_info = True

PROJECT_ROOT = Path(__file__).parent
CONTEXT_FILE = PROJECT_ROOT / "ey_context.md"
TAXONOMY_FILE = PROJECT_ROOT / "taxonomy.yaml"
CACHE_DIR = PROJECT_ROOT / ".cache" / "insights"
CACHE_TTL_SECONDS = 14 * 24 * 60 * 60

MAX_OUTPUT_TOKENS = 2000  # generous: leaves room for Gemini thinking + full card
TEMPERATURE = 0
MAX_WORKERS = 2  # conservative across providers (Gemini free tier ~10 RPM)
RETRY_ATTEMPTS = 2
BACKOFF_BY_KIND = {
    "rate_limit": (45, 75),      # 429: wait through the quota window
    "server_overload": (5, 15),  # 503/500: transient backend hiccup
}

CONFIDENCE_VALUES = ["low", "medium", "high"]

# Module-level error log — reset each analyze_articles() call. Surfaces silent failures.
_LAST_ERRORS: list[dict] = []


class InsightCard(BaseModel):
    """Schema for one insight card. All fields optional with defaults so a
    partial response from a weaker provider still yields a usable card — the UI
    guards every field individually."""

    category: str = "Uncategorized"
    key_signal: str = ""
    what_changed: str = ""
    why_it_matters: str = ""
    action_implications_for_ey: str = ""
    tags: list[str] = Field(default_factory=list)
    confidence: str = "medium"


def get_last_errors() -> list[dict]:
    """Return error records captured during the most recent analyze_articles() run."""
    return list(_LAST_ERRORS)


def _cache_key(url: str, preview: str | None, output_language: str = "English") -> str:
    raw = (url + "||" + (preview or "") + "||" + output_language).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _cache_read(
    url: str, preview: str | None, output_language: str = "English"
) -> dict | None:
    path = _cache_path(_cache_key(url, preview, output_language))
    if not path.exists():
        return None
    if time.time() - path.stat().st_mtime > CACHE_TTL_SECONDS:
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _cache_write(
    url: str, preview: str | None, card: dict, output_language: str = "English"
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(_cache_key(url, preview, output_language))
    try:
        path.write_text(json.dumps(card, ensure_ascii=False, indent=2))
    except OSError:
        pass


def load_context(output_language: str = "English") -> tuple[str, list[str]]:
    """Read ey_context.md + taxonomy.yaml, return (system_text, categories).

    ``output_language`` sets the language of the card's narrative fields; the
    controlled-vocabulary fields (category, tags, confidence) stay English.
    """
    ey_context = CONTEXT_FILE.read_text(encoding="utf-8")
    taxonomy = yaml.safe_load(TAXONOMY_FILE.read_text(encoding="utf-8"))

    categories = [c["name"] for c in taxonomy["categories"]]
    category_block = "\n".join(
        f"- **{c['name']}**: {c['description']}" for c in taxonomy["categories"]
    )
    tags_hint = ", ".join(taxonomy.get("tags_hint", []))

    system_text = f"""You are an analyst supporting EY's Responsible AI service line. For each news article you receive, produce a single structured insight card. Your output is read by EY consultants — be sharp, specific, and honestly calibrated.

# EY Responsible AI Offering — Context

{ey_context}

# Category taxonomy (assign exactly one)

{category_block}

# Tag hints (use these where applicable; you may add adjacent terms)

{tags_hint}

# Validation triplet

Each card must answer: what happened (key_signal) → why does it matter (why_it_matters) → what should be done (action_implications_for_ey).

# Source provenance

Each article includes a source registry name and tier (1 = regulator/standards body, 2 = frontier AI lab, 3 = aggregator, 4 = consultancy, 5 = incident database). Use tier to calibrate confidence: tier 1 published material → confidence: high unless content is sparse; tier 3 aggregator → confidence: medium at best; tier 4/5 use your judgment. The suggested category is a hint — override if the article warrants it.

# Output format

Respond ONLY with a single valid JSON object matching the required schema — fields: category, key_signal, what_changed, why_it_matters, action_implications_for_ey, tags (array of strings), confidence (one of: low, medium, high). Output nothing else: no prose, no markdown fences.

# Output language

Write the narrative fields — key_signal, what_changed, why_it_matters, action_implications_for_ey — in {output_language}. Keep `category` as one of the exact English category names listed above, keep `tags` in English, and keep `confidence` as one of: low, medium, high. Never translate category, tags, or confidence.
"""

    return system_text, categories


def _user_message(article: dict, preview: str | None) -> str:
    parts = [
        f"Source registry name: {article.get('source_name', 'Unknown')} (Tier {article.get('source_tier', 'unknown')})",
        f"Suggested category hint: {article.get('default_category') or 'no hint — use your judgment'}",
        f"Title: {article.get('title', '')}",
        f"Publisher: {article.get('source', '') or 'Unknown'}",
        f"Published: {article.get('published', '') or 'Unknown'}",
        f"URL: {article.get('link', '')}",
    ]
    if preview:
        parts.append(f"\nPreview:\n{preview}")
    else:
        parts.append("\nPreview: (none available — calibrate confidence accordingly)")
    return "\n".join(parts)


def _classify_retryable(exc: Exception) -> str | None:
    """Return 'rate_limit' | 'server_overload' | None.

    Prefers LiteLLM's typed exceptions, falls back to string matching so the
    classification holds regardless of which provider raised.
    """
    if isinstance(exc, litellm.RateLimitError):
        return "rate_limit"
    if isinstance(exc, (litellm.ServiceUnavailableError, litellm.InternalServerError)):
        return "server_overload"
    s = str(exc)
    if "RESOURCE_EXHAUSTED" in s or "429" in s or "RateLimitError" in s or "rate limit" in s.lower():
        return "rate_limit"
    if any(t in s for t in ("UNAVAILABLE", "503", "500 ", "INTERNAL")) or "overloaded" in s.lower():
        return "server_overload"
    return None


def _log_error(article: dict, error: str, kind: str = "other") -> None:
    _LAST_ERRORS.append(
        {
            "source_name": article.get("source_name", "unknown"),
            "link": article.get("link", ""),
            "title": (article.get("title") or "")[:120],
            "error": error[:300],
            "kind": kind,
        }
    )
    print(
        f"[analyze] {article.get('source_name', '?')} — {error[:200]}",
        file=sys.stderr,
    )


def _response_format(cfg: LLMConfig):
    """Pick the structured-output mode declared for this provider.

    Providers with native strict JSON schema (OpenAI, Gemini) get the Pydantic
    schema. JSON-mode-only providers (e.g. DeepSeek) get ``{"type":
    "json_object"}`` — our own ``InsightCard`` validation backstops the shape.
    The system prompt names every field and the literal word "json", which JSON
    mode requires. We trust ``cfg.schema_mode`` rather than LiteLLM's
    supports_response_schema(), which misreports DeepSeek as schema-capable.
    """
    if cfg.schema_mode == "schema":
        return InsightCard
    return {"type": "json_object"}


def _normalize(card: dict) -> dict:
    """Coerce confidence into the allowed set; leave everything else as-is."""
    conf = str(card.get("confidence", "medium")).strip().lower()
    card["confidence"] = conf if conf in CONFIDENCE_VALUES else "medium"
    return card


def analyze_article(
    cfg: LLMConfig,
    system_text: str,
    article: dict,
    preview: str | None,
) -> dict | None:
    """Single-article LLM call via LiteLLM. Returns parsed card dict or None.

    Retries on rate-limit / server-overload with jittered backoff. Parse and
    validation failures fail fast and are recorded in _LAST_ERRORS.
    """
    # gemini-2.5-flash thinks by default and can eat the token budget, truncating
    # the JSON. Disable thinking for Gemini; drop_params makes it a no-op elsewhere.
    extra = {"reasoning_effort": "disable"} if cfg.provider == "gemini" else {}

    response = None
    for attempt in range(RETRY_ATTEMPTS + 1):
        try:
            response = litellm.completion(
                model=cfg.model,
                api_key=cfg.api_key,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": _user_message(article, preview)},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_OUTPUT_TOKENS,
                response_format=_response_format(cfg),
                **extra,
            )
            break
        except Exception as exc:
            kind = _classify_retryable(exc)
            if kind and attempt < RETRY_ATTEMPTS:
                lo, hi = BACKOFF_BY_KIND[kind]
                wait = random.uniform(lo, hi) + (attempt * 5)
                time.sleep(wait)
                continue
            _log_error(article, f"{type(exc).__name__}: {exc}", kind or "other")
            return None

    if response is None:
        return None

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        content = None
    if not content:
        _log_error(article, "empty response content (likely max_tokens truncation)")
        return None

    try:
        card = InsightCard.model_validate_json(content)
    except ValidationError as exc:
        _log_error(article, f"ValidationError: {exc}")
        return None

    return _normalize(card.model_dump())


def analyze_articles(
    articles: list[dict],
    previews: dict[str, str | None],
    output_language: str = "English",
) -> dict[str, dict | None]:
    """Analyze many articles in parallel with disk caching. Returns {url: card_or_None}.

    Cards are written/read per ``output_language`` (it is part of the cache key),
    so switching language regenerates rather than returning stale cards.
    """
    _LAST_ERRORS.clear()
    if not articles:
        return {}

    results: dict[str, dict | None] = {}
    to_call: list[dict] = []
    for art in articles:
        url = art["link"]
        cached = _cache_read(url, previews.get(url), output_language)
        if cached is not None:
            results[url] = cached
        else:
            to_call.append(art)

    if not to_call:
        return results

    cfg = get_active_config()
    if not cfg.is_ready:
        for art in to_call:
            results[art["link"]] = None
        return results

    system_text, _ = load_context(output_language)

    def _run_one(art: dict) -> tuple[str, dict | None]:
        url = art["link"]
        preview = previews.get(url)
        card = analyze_article(cfg, system_text, art, preview)
        if card is not None:
            _cache_write(url, preview, card, output_language)
        return url, card

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for url, card in ex.map(_run_one, to_call):
            results[url] = card

    return results


__all__ = [
    "InsightCard",
    "load_context",
    "analyze_article",
    "analyze_articles",
    "get_last_errors",
    "CONFIDENCE_VALUES",
]

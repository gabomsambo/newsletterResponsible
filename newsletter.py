"""Newsletter assembly + rendering.

Turns the fetched + analyzed insight cards into a shareable weekly edition:
cover header → LLM "this week in 60 seconds" executive summary → top must-reads →
cards grouped by taxonomy category. Renders to Markdown and a self-contained,
styled HTML document (opens standalone; prints to PDF from a browser).

Reuses the provider-agnostic LLM layer (llm_config + litellm) for the summary
and the taxonomy category order from taxonomy.yaml. No new dependencies.
"""

import html
from datetime import date, datetime, timezone
from pathlib import Path

import litellm
import yaml

from llm_config import get_active_config

PROJECT_ROOT = Path(__file__).parent
TAXONOMY_FILE = PROJECT_ROOT / "taxonomy.yaml"

CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1}
CONFIDENCE_COLOR = {"high": "#1a7f37", "medium": "#0969da", "low": "#bf8700"}

TITLE = "EY Responsible AI Watch"
DISCLAIMER = "AI-generated interpretation — verify before sharing externally."

MUST_READ_COUNT = 3
SUMMARY_MAX_TOKENS = 500


def _category_order() -> list[str]:
    """Ordered category names from taxonomy.yaml (same source the analyzer uses)."""
    taxonomy = yaml.safe_load(TAXONOMY_FILE.read_text(encoding="utf-8"))
    return [c["name"] for c in taxonomy["categories"]]


def _sort_key(card: dict) -> tuple:
    """Tier-1 first, then higher confidence, then newer (recency tiebreaker)."""
    tier = card.get("source_tier", 99)
    conf = CONFIDENCE_RANK.get(card.get("confidence", "medium"), 2)
    ts = card.get("published_ts") or 0
    return (tier, -conf, -ts)


def is_low_quality(card: dict | None) -> bool:
    """Whether a card should default to excluded from the newsletter.

    True for missing cards, low confidence, or ones the model itself flagged as
    having limited relevance to EY. The relevance phrase is English-oriented, so
    for other output languages only the confidence rule applies.
    """
    if not card:
        return True
    if str(card.get("confidence", "")).lower() == "low":
        return True
    impl = (card.get("action_implications_for_ey") or "").lower()
    return "limited direct relevance" in impl or "limited relevance" in impl


def _merge(
    items: list[dict],
    insights: dict[str, dict | None],
) -> list[dict]:
    """Flatten each item that has an insight into one dict (item + card fields)."""
    merged: list[dict] = []
    for it in items:
        card = insights.get(it.get("link", ""))
        if not card:
            continue
        merged.append({**it, **card})
    return merged


def generate_exec_summary(cards: list[dict], output_language: str = "English") -> str:
    """LLM synthesis of the week across cards. Returns '' on any failure or no key."""
    cfg = get_active_config()
    if not cfg.is_ready or not cards:
        return ""

    digest = "\n".join(
        f"- [{c.get('category', 'Uncategorized')}] {c.get('title', '')}: "
        f"{c.get('key_signal', '')}"
        for c in cards[:25]
    )
    system_text = (
        "You are the editor of EY's Responsible AI weekly briefing for consultants. "
        "Write a concise executive summary of this week's most important Responsible AI "
        "developments, synthesizing across the items (themes, not a list). "
        "3–5 sentences, plain prose, no bullet points, no preamble, no heading. "
        f"Write in {output_language}."
    )
    extra = {"reasoning_effort": "disable"} if cfg.provider == "gemini" else {}
    try:
        response = litellm.completion(
            model=cfg.model,
            api_key=cfg.api_key,
            messages=[
                {"role": "system", "content": system_text},
                {"role": "user", "content": f"This week's items:\n{digest}"},
            ],
            temperature=0.3,
            max_tokens=SUMMARY_MAX_TOKENS,
            **extra,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception:
        return ""


def build_newsletter(
    items: list[dict],
    previews: dict[str, str | None],
    insights: dict[str, dict | None],
    output_language: str = "English",
    edition_date: date | None = None,
    coverage: str | None = None,
) -> dict:
    """Assemble the newsletter data structure from fetched + analyzed cards.

    ``coverage`` is an optional human label for the time window (e.g. "Last 7
    days") shown in the cover stats.
    """
    cards = _merge(items, insights)
    cards.sort(key=_sort_key)

    must_reads = cards[:MUST_READ_COUNT]

    order = _category_order()
    known = set(order)
    sections: list[dict] = []
    for cat in order:
        cat_cards = sorted(
            (c for c in cards if c.get("category") == cat), key=_sort_key
        )
        if cat_cards:
            sections.append({"category": cat, "cards": cat_cards})
    other = sorted(
        (c for c in cards if c.get("category") not in known), key=_sort_key
    )
    if other:
        sections.append({"category": "Other", "cards": other})

    d = edition_date or date.today()
    return {
        "title": TITLE,
        "subtitle": f"Week of {d:%B} {d.day}, {d.year}",
        "article_count": len(cards),
        "language": output_language,
        "coverage": coverage,
        "exec_summary": generate_exec_summary(cards, output_language),
        "must_reads": must_reads,
        "sections": sections,
        "disclaimer": DISCLAIMER,
    }


def _fmt_date(ts) -> str:
    """UTC epoch -> 'Mon D, YYYY', or '' if missing."""
    if not ts:
        return ""
    d = datetime.fromtimestamp(ts, timezone.utc)
    return f"{d:%b} {d.day}, {d.year}"


def _meta_line(card: dict) -> str:
    bits = [card.get("source_name", "?"), f"Tier {card.get('source_tier', '?')}"]
    conf = card.get("confidence")
    if conf:
        bits.append(f"confidence: {conf}")
    dt = _fmt_date(card.get("published_ts"))
    if dt:
        bits.append(dt)
    return " · ".join(str(b) for b in bits)


# ---------------------------------------------------------------- Markdown

def render_markdown(nl: dict) -> str:
    lines: list[str] = []
    lines.append(f"# {nl['title']}")
    lines.append(f"### {nl['subtitle']}")
    stat = f"{nl['article_count']} insights · language: {nl['language']}"
    if nl.get("coverage"):
        stat += f" · {nl['coverage']}"
    lines.append(f"_{stat}_")
    lines.append("")

    if nl.get("exec_summary"):
        lines.append("## This week in 60 seconds")
        lines.append(nl["exec_summary"])
        lines.append("")

    if nl.get("must_reads"):
        lines.append("## Top must-reads")
        for c in nl["must_reads"]:
            title = c.get("title", "Untitled")
            link = c.get("link", "")
            lines.append(f"- **[{title}]({link})** — {c.get('key_signal', '')}")
            lines.append(f"  _{_meta_line(c)}_")
        lines.append("")

    for section in nl["sections"]:
        lines.append(f"## {section['category']}")
        lines.append("")
        for c in section["cards"]:
            title = c.get("title", "Untitled")
            link = c.get("link", "")
            lines.append(f"### [{title}]({link})")
            lines.append(f"`{_meta_line(c)}`")
            lines.append("")
            if c.get("key_signal"):
                lines.append(f"**Key signal.** {c['key_signal']}")
                lines.append("")
            if c.get("why_it_matters"):
                lines.append(f"**Why it matters.** {c['why_it_matters']}")
                lines.append("")
            if c.get("action_implications_for_ey"):
                lines.append(f"**Action for EY.** {c['action_implications_for_ey']}")
                lines.append("")
            tags = c.get("tags") or []
            if tags:
                lines.append("")
                lines.append("Tags: " + " · ".join(f"`{t}`" for t in tags))
            lines.append("")
            lines.append("---")
            lines.append("")

    lines.append(f"_{nl['disclaimer']}_")
    return "\n".join(lines)


# ---------------------------------------------------------------- HTML

def _h(text) -> str:
    return html.escape(str(text), quote=True)


def _card_html(card: dict) -> str:
    title = _h(card.get("title", "Untitled"))
    link = _h(card.get("link", "#"))
    conf = card.get("confidence", "medium")
    color = CONFIDENCE_COLOR.get(conf, "#0969da")
    parts = [
        '<div class="card">',
        f'<h3><a href="{link}">{title}</a></h3>',
        f'<div class="meta"><span class="badge">{_h(card.get("source_name", "?"))} '
        f'· Tier {_h(card.get("source_tier", "?"))}</span>'
        f'<span class="pill" style="background:{color}">{_h(conf)}</span></div>',
    ]
    for label, key in (
        ("Key signal", "key_signal"),
        ("Why it matters", "why_it_matters"),
        ("Action for EY", "action_implications_for_ey"),
    ):
        if card.get(key):
            parts.append(f'<p><strong>{label}.</strong> {_h(card[key])}</p>')
    tags = card.get("tags") or []
    if tags:
        chips = "".join(f'<span class="tag">{_h(t)}</span>' for t in tags)
        parts.append(f'<div class="tags">{chips}</div>')
    parts.append("</div>")
    return "".join(parts)


def render_html(nl: dict) -> str:
    blocks: list[str] = []

    if nl.get("exec_summary"):
        blocks.append(
            '<section class="summary"><h2>This week in 60 seconds</h2>'
            f"<p>{_h(nl['exec_summary'])}</p></section>"
        )

    if nl.get("must_reads"):
        items = "".join(
            f'<li><a href="{_h(c.get("link", "#"))}">{_h(c.get("title", "Untitled"))}</a>'
            f' — {_h(c.get("key_signal", ""))}'
            f'<div class="meta-sm">{_h(_meta_line(c))}</div></li>'
            for c in nl["must_reads"]
        )
        blocks.append(
            f'<section class="mustreads"><h2>Top must-reads</h2><ul>{items}</ul></section>'
        )

    for section in nl["sections"]:
        cards = "".join(_card_html(c) for c in section["cards"])
        blocks.append(
            f'<section><h2 class="cat">{_h(section["category"])}</h2>{cards}</section>'
        )

    body = "\n".join(blocks)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_h(nl['title'])} — {_h(nl['subtitle'])}</title>
<style>
  :root {{ --charcoal:#2e2e38; --yellow:#ffe600; --line:#e6e6ea; --muted:#6b6b76; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:#f4f4f6; color:#1a1a22;
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    line-height:1.55; }}
  .wrap {{ max-width:760px; margin:0 auto; background:#fff; }}
  header {{ background:var(--charcoal); color:#fff; padding:32px 40px;
    border-bottom:6px solid var(--yellow); }}
  header h1 {{ margin:0; font-size:26px; letter-spacing:.3px; }}
  header .sub {{ margin-top:6px; font-size:15px; color:#d6d6dd; }}
  header .stat {{ margin-top:10px; font-size:13px; color:#9a9aa6; }}
  main {{ padding:24px 40px 8px; }}
  section {{ margin-bottom:28px; }}
  h2 {{ font-size:19px; margin:24px 0 12px; }}
  h2.cat {{ border-left:4px solid var(--yellow); padding-left:10px; }}
  .summary {{ background:#fafaf3; border:1px solid #efeccb; border-radius:8px;
    padding:16px 20px; }}
  .summary h2 {{ margin-top:0; }}
  .mustreads ul {{ list-style:none; padding:0; margin:0; }}
  .mustreads li {{ padding:10px 0; border-bottom:1px solid var(--line); }}
  .mustreads a {{ color:#1a1a22; font-weight:600; text-decoration:none; }}
  .card {{ border:1px solid var(--line); border-radius:8px; padding:16px 18px;
    margin-bottom:14px; }}
  .card h3 {{ margin:0 0 8px; font-size:16px; }}
  .card h3 a {{ color:#1a1a22; text-decoration:none; }}
  .card p {{ margin:6px 0; font-size:14px; }}
  .meta {{ display:flex; gap:8px; align-items:center; margin-bottom:8px; flex-wrap:wrap; }}
  .meta-sm {{ font-size:12px; color:var(--muted); margin-top:3px; }}
  .badge {{ font-size:12px; color:var(--muted); background:#f4f4f6;
    padding:2px 8px; border-radius:12px; }}
  .pill {{ font-size:11px; color:#fff; padding:2px 9px; border-radius:12px;
    text-transform:capitalize; }}
  .tags {{ margin-top:10px; }}
  .tag {{ display:inline-block; font-size:11px; color:#44444f; background:#f0f0f3;
    border-radius:10px; padding:2px 8px; margin:0 5px 5px 0; }}
  footer {{ padding:18px 40px 32px; color:var(--muted); font-size:12px;
    border-top:1px solid var(--line); }}
  a {{ color:#0969da; }}
</style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>{_h(nl['title'])}</h1>
      <div class="sub">{_h(nl['subtitle'])}</div>
      <div class="stat">{_h(nl['article_count'])} insights · language: {_h(nl['language'])}{(' · ' + _h(nl['coverage'])) if nl.get('coverage') else ''}</div>
    </header>
    <main>
{body}
    </main>
    <footer>{_h(nl['disclaimer'])}</footer>
  </div>
</body>
</html>"""


__all__ = [
    "build_newsletter",
    "generate_exec_summary",
    "is_low_quality",
    "render_markdown",
    "render_html",
]

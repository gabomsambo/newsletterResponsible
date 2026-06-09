"""Streamlit web UI for MiniResponsibleAIAgent."""

import json
import time
from datetime import datetime, timedelta, timezone

import streamlit as st

from analyze import analyze_articles, get_last_errors
from llm_config import get_active_config
from newsletter import build_newsletter, is_low_quality, render_html, render_markdown
from sources import DEFAULT_QUERY, fetch_all, get_previews, load_registry

# Display label -> language name passed to the LLM. The insight cards' narrative
# fields are written in this language; sources stay broad/English (FETCH_*).
INSIGHT_LANGUAGES = {
    "English": "English",
    "Español": "Spanish",
    "Português": "Portuguese",
    "Français": "French",
    "Deutsch": "German",
    "Italiano": "Italian",
}
FETCH_LANG, FETCH_COUNTRY = "en", "US"  # always pull the authoritative global sources

# Label -> lookback in days (None = no lower bound; "custom" = pick a date range).
TIME_WINDOWS = {
    "Last 24 hours": 1,
    "Last 7 days": 7,
    "Last 30 days": 30,
    "All time": None,
    "Custom range…": "custom",
}

CONFIDENCE_COLOR = {"high": "green", "medium": "blue", "low": "orange"}

st.set_page_config(page_title="Responsible AI EWFS Watch", layout="wide")
st.title("Responsible AI EWFS Watch")
st.caption("Insights, signals, and updates on Responsible AI — grounded in EY's RAI offering.")

llm = get_active_config()
api_key_present = llm.is_ready

registry = load_registry()
all_source_names = [s["name"] for s in registry["sources"]]
default_keywords = registry["defaults"].get("global_keywords", [])

with st.sidebar:
    st.header("Settings")
    lang_label = st.selectbox(
        "Insight language",
        list(INSIGHT_LANGUAGES.keys()),
        help="Language the insight cards are written in. Sources stay global/English.",
    )
    output_language = INSIGHT_LANGUAGES[lang_label]
    count = st.slider("Number of articles", min_value=5, max_value=100, value=20, step=5)

    window_label = st.selectbox(
        "Time window",
        list(TIME_WINDOWS.keys()),
        index=list(TIME_WINDOWS).index("Last 7 days"),
        help="Only include news published in this window. Applies on the next Fetch.",
    )
    win = TIME_WINDOWS[window_label]
    start_ts = end_ts = None
    if win == "custom":
        default_start = (datetime.now(timezone.utc) - timedelta(days=7)).date()
        today = datetime.now(timezone.utc).date()
        dr = st.date_input("Date range", value=(default_start, today))
        start_d = dr[0] if isinstance(dr, (list, tuple)) else dr
        end_d = dr[1] if isinstance(dr, (list, tuple)) and len(dr) > 1 else None
        start_ts = datetime(start_d.year, start_d.month, start_d.day, tzinfo=timezone.utc).timestamp()
        if end_d is not None:
            end_ts = (
                datetime(end_d.year, end_d.month, end_d.day, tzinfo=timezone.utc)
                + timedelta(days=1)
            ).timestamp()
    elif win is not None:
        start_ts = time.time() - win * 86400

    order_label = st.radio("Order", ["Source diversity", "Newest first"], horizontal=True)
    order = "newest" if order_label == "Newest first" else "diversity"

    query = st.text_area(
        "Search query (Google News default source)",
        value=DEFAULT_QUERY,
        height=120,
        help="Use OR for alternatives. Quotes for exact phrases.",
    )

    st.divider()
    st.subheader("Sources")
    enabled = st.multiselect(
        "Enabled sources",
        options=all_source_names,
        default=all_source_names,
        help="Uncheck to skip a source this run.",
    )

    st.subheader("Keyword filter")
    kw_text = st.text_area(
        "Keywords (one per line). Applied only to sources marked keyword_filter in sources.yaml.",
        value="\n".join(default_keywords),
        height=180,
    )
    keywords = [k.strip() for k in kw_text.splitlines() if k.strip()]

    st.divider()
    fetch_clicked = st.button("Fetch news", type="primary", use_container_width=True)

    if api_key_present:
        st.caption(f"Insight mode: **on** — {llm.label}")
    else:
        st.caption(f"Insight mode: **off** — {llm.error}")

if fetch_clicked or "items" not in st.session_state:
    with st.spinner("Fetching latest articles from enabled sources..."):
        items = fetch_all(
            FETCH_LANG,
            FETCH_COUNTRY,
            enabled_sources=enabled,
            keyword_override=keywords,
            query_override=query,
            start_ts=start_ts,
            end_ts=end_ts,
            order=order,
        )
        st.session_state["items"] = items[:count]
    st.session_state["previews"] = {}
    st.session_state["insights"] = {}
    for k in ("nl_md", "nl_html"):
        st.session_state.pop(k, None)

items = st.session_state["items"]

if items and not st.session_state.get("previews"):
    with st.spinner(f"Loading previews for {len(items)} articles..."):
        st.session_state["previews"] = get_previews([it["link"] for it in items])

previews = st.session_state.get("previews", {})

lang_changed = st.session_state.get("insight_lang") != output_language
if items and api_key_present and (not st.session_state.get("insights") or lang_changed):
    with st.spinner(f"Generating insights for {len(items)} articles ({lang_label})..."):
        st.session_state["insights"] = analyze_articles(items, previews, output_language)
        st.session_state["insight_errors"] = get_last_errors()
        st.session_state["insight_lang"] = output_language
    for k in ("nl_md", "nl_html"):
        st.session_state.pop(k, None)

insights = st.session_state.get("insights", {})
insight_errors = st.session_state.get("insight_errors", [])

# Seed smart newsletter-selection defaults whenever the fetched set changes.
# Keyed on the link signature: a re-fetch reseeds; a language switch (same items)
# preserves the user's manual checkbox choices.
if items and api_key_present:
    sig = tuple(it["link"] for it in items)
    if st.session_state.get("sel_sig") != sig:
        st.session_state["sel_sig"] = sig
        for it in items:
            st.session_state[f"inc::{it['link']}"] = not is_low_quality(
                insights.get(it["link"])
            )

if not items:
    st.warning("No results. Try a broader query or different language.")
else:
    if api_key_present:
        st.info(
            "AI-generated interpretation — verify before sharing externally.",
            icon=None,
        )
        if insights and not any(v for v in insights.values()):
            st.error("All insight generations failed — showing raw previews only.")
        elif insight_errors:
            rate_limited = sum(1 for e in insight_errors if e.get("kind") == "rate_limit")
            overloaded = sum(1 for e in insight_errors if e.get("kind") == "server_overload")
            total_failed = len(insight_errors)
            if rate_limited:
                st.warning(
                    f"⚠️ {total_failed} of {len(items)} insights failed — {rate_limited} hit the {llm.label} rate limit. "
                    "Wait ~1 minute and click **Fetch news** again; successful items are cached and won't re-fetch."
                )
            elif overloaded:
                st.warning(
                    f"⚠️ {total_failed} of {len(items)} insights failed — {overloaded} hit transient {llm.label} backend overload. "
                    "Click **Fetch news** again; cached items load instantly and only the failed ones re-attempt."
                )
            else:
                st.warning(f"⚠️ {total_failed} of {len(items)} insights failed. See details below.")
            with st.expander(f"Failure details ({total_failed})"):
                for e in insight_errors:
                    st.caption(f"**{e['source_name']}** — {e['title']}")
                    st.code(e["error"], language=None)
    else:
        st.warning(
            f"Insight mode is off — {llm.error} "
            "Set `LLM_PROVIDER` and the matching API key in `.env.local` to see "
            "category, confidence, and EY action implications for each article."
        )

    items_export = [
        {**it, "preview": previews.get(it["link"]), "insight": insights.get(it["link"])}
        for it in items
    ]

    col1, col2 = st.columns([3, 1])
    col1.success(f"Found {len(items)} articles")
    col2.download_button(
        "Download JSON",
        data=json.dumps(items_export, indent=2, ensure_ascii=False),
        file_name="responsible_ai_watch.json",
        mime="application/json",
        use_container_width=True,
    )

    if api_key_present and any(insights.values()):
        st.divider()
        st.subheader("📰 Newsletter")
        selected = [it for it in items if st.session_state.get(f"inc::{it['link']}")]
        st.caption(
            f"{len(selected)} of {len(items)} cards selected — low-confidence / "
            "limited-relevance cards are unchecked by default. Edit selections below, "
            "then build."
        )
        if st.button("Build newsletter", use_container_width=True, disabled=not selected):
            with st.spinner("Assembling newsletter (synthesizing executive summary)..."):
                nl = build_newsletter(
                    selected, previews, insights, output_language, coverage=window_label
                )
                st.session_state["nl_md"] = render_markdown(nl)
                st.session_state["nl_html"] = render_html(nl)
        if st.session_state.get("nl_md"):
            d1, d2 = st.columns(2)
            d1.download_button(
                "⬇ Markdown",
                data=st.session_state["nl_md"],
                file_name="ey_rai_watch.md",
                mime="text/markdown",
                use_container_width=True,
            )
            d2.download_button(
                "⬇ HTML",
                data=st.session_state["nl_html"],
                file_name="ey_rai_watch.html",
                mime="text/html",
                use_container_width=True,
            )
            with st.expander("Preview", expanded=True):
                st.markdown(st.session_state["nl_md"])

    for it in items:
        preview = previews.get(it["link"])
        insight = insights.get(it["link"])

        with st.container(border=True):
            if api_key_present and insight is not None:
                st.checkbox("Include in newsletter", key=f"inc::{it['link']}")
            st.markdown(f"### [{it['title']}]({it['link']})")
            src_tag = f"📡 {it.get('source_name', '?')} · Tier {it.get('source_tier', '?')}"
            st.caption(src_tag)
            meta = " — ".join(x for x in (it.get("source", ""), it.get("published", "")) if x)
            if meta:
                st.caption(meta)

            if insight is None:
                if preview:
                    st.write(preview)
                else:
                    st.caption("_No preview available — open the link to read._")
                if api_key_present:
                    st.warning("Insight generation failed — showing raw preview only.")
                continue

            cat = insight.get("category", "Uncategorized")
            conf = insight.get("confidence", "medium")
            conf_color = CONFIDENCE_COLOR.get(conf, "blue")
            st.markdown(
                f":gray-background[**{cat}**] &nbsp; "
                f":{conf_color}-background[Confidence: {conf}]"
            )

            if insight.get("key_signal"):
                st.markdown(f"**{insight['key_signal']}**")

            if insight.get("what_changed"):
                st.markdown(f"**What changed.** {insight['what_changed']}")
            if insight.get("why_it_matters"):
                st.markdown(f"**Why it matters.** {insight['why_it_matters']}")
            if insight.get("action_implications_for_ey"):
                st.markdown(
                    f"**Action implications for EY.** {insight['action_implications_for_ey']}"
                )

            tags = insight.get("tags") or []
            if tags:
                st.caption("Tags · " + " · ".join(f"`{t}`" for t in tags))

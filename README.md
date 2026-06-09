# MiniResponsibleAIAgent

Fetches Responsible AI news from a tiered registry of curated sources (regulators, frontier AI labs, consultancies, incident DB, plus a Google News catch-all) and turns each article into a structured **insight card** — category, key signal, what changed, why it matters, action implications for EY, tags, and a self-reported confidence level.

From those cards it assembles a one-click **weekly newsletter** (executive summary, top must-reads, cards grouped by category) you can download as Markdown or styled HTML. Highlights:

- **Any LLM provider** — OpenAI, Google Gemini, or DeepSeek, chosen by one env var (via [LiteLLM](https://docs.litellm.ai)).
- **Output in any language** — cards and the newsletter are written in your chosen language; the controlled fields (category, confidence, tags) stay canonical English.
- **Time window + ordering** — limit to the last 24h / 7d / 30d / custom range, sorted by source diversity or newest-first.
- **Smart selection + curation** — low-confidence / low-relevance cards are auto-excluded; tick/untick any card before building.

## Requirements

- Python 3.10 or newer ([download](https://www.python.org/downloads/))

## Setup (one time)

```bash
pip install -r requirements.txt
cp .env.example .env.local   # a pre-filled .env.local already ships in the folder
# then open .env.local, set LLM_PROVIDER, and paste the matching API key
```

The app is **provider-agnostic** (powered by [LiteLLM](https://docs.litellm.ai)). Pick any one provider by setting `LLM_PROVIDER` and the matching key in `.env.local`:

| `LLM_PROVIDER` | API key var | Default model | Get a key |
|----------------|-------------|---------------|-----------|
| `openai`   | `OPENAI_API_KEY`   | `gpt-4o-mini`      | [platform.openai.com](https://platform.openai.com/api-keys) |
| `gemini`   | `GEMINI_API_KEY`   | `gemini-2.5-flash`| [Google AI Studio](https://aistudio.google.com/apikey) |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat`   | [platform.deepseek.com](https://platform.deepseek.com/api_keys) |

Override the model for any provider with `LLM_MODEL=<model>`. Switching providers is just an edit to `.env.local` — no code change. Without a key the app still runs — it just shows raw headlines + previews without the insight card layer.

`.env.local` is git-ignored but travels when you copy the folder, so moving to a new machine is just `pip install -r requirements.txt` and you're ready.

## Run — Web UI (recommended)

```bash
streamlit run app.py
```

Opens a browser at `http://localhost:8501`.

**Sidebar controls:**
- **Insight language** — the language the cards + newsletter are written in (sources stay global/English).
- **Number of articles**, **Time window** (Last 24h / 7d / 30d / All / custom range), **Order** (Source diversity or Newest first).
- **Sources** and **Keyword filter** — toggle sources and override keywords for this run.

Hit **Fetch news** to pull and analyze. Each card has an **Include in newsletter** checkbox (low-confidence / low-relevance cards start unchecked). **Download JSON** exports the raw articles + insights.

**Newsletter:** click **Build newsletter** to assemble the selected cards into an edition — executive summary, top must-reads, and cards grouped by category — then **Download** it as Markdown or self-contained HTML (the HTML opens standalone and prints to PDF from the browser).

## Run — Command line (headlines only, no LLM)

```bash
python sources.py                                # 20 latest articles, all sources (English)
python sources.py --count 50                     # more articles
python sources.py --lang es --country ES         # noticias en español
python sources.py --source NIST,OpenAI           # only the named sources
python sources.py --tier 1                       # only tier-1 regulators
python sources.py --days 7 --order newest        # last 7 days, newest first
python sources.py --keywords "AI Act,governance" # override the keyword filter
python sources.py --json out.json                # save to JSON
python sources.py --help                         # all options
```

## Tuning the insight output

Three editable files control how the pipeline behaves:

- **`ey_context.md`** — the EY Responsible AI offering description + tone instructions. Edit this to refine what "action implications for EY" should sound like, or to add new sector focus.
- **`taxonomy.yaml`** — the six categories and tag hints. Edit category names/descriptions or add new tag suggestions.
- **`sources.yaml`** — the 14-source registry, per-source caps, keyword-filter toggles, global keywords, dedup threshold, and User-Agent. Add, remove, or re-tier sources here. The sidebar's keyword textarea and source toggles override the YAML for the current session only.

No code change or restart needed — edits are picked up on the next **Fetch news** click.

## Cost

Each 20-article run costs roughly a fraction of a cent on the lightweight default models (Gemini 2.5 Flash, GPT-4o-mini, DeepSeek-chat). Results are cached on disk for 14 days, so re-fetching the same articles is free.
# newsletterResponsible

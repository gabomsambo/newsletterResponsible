"""Provider-agnostic LLM configuration.

The whole app talks to exactly one LLM provider per run, chosen explicitly via
the ``LLM_PROVIDER`` env var. Supported: openai, gemini, deepseek. Adding a new
LiteLLM-supported provider is a one-line entry in ``PROVIDERS`` below — no other
code change needed.

Env contract (set the key that matches LLM_PROVIDER):
    LLM_PROVIDER=gemini|openai|deepseek
    LLM_MODEL=<optional model override>
    OPENAI_API_KEY=...
    GEMINI_API_KEY=...
    DEEPSEEK_API_KEY=...

Values are read from .env.local first (takes precedence), then .env, then the
real process environment. None of these override variables already set in the
shell, so a deployment can inject keys without a file.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent

# .env.local wins over .env; load_dotenv never overrides already-set env vars,
# so loading the more specific file first gives it precedence.
load_dotenv(PROJECT_ROOT / ".env.local")
load_dotenv(PROJECT_ROOT / ".env")

# provider key -> how to reach it through LiteLLM.
#   default_model:  used when LLM_MODEL is not set
#   prefix:         LiteLLM routing prefix ("<prefix>/<model>")
#   key_env:        env var holding the API key
#   label:          human-facing name for the UI
#   schema_mode:    structured-output capability —
#                     "schema"      = native strict JSON schema (pass a Pydantic model)
#                     "json_object" = JSON mode only (pass {"type":"json_object"})
#                   Declared explicitly because LiteLLM's supports_response_schema()
#                   wrongly reports True for DeepSeek (its API rejects json_schema).
PROVIDERS: dict[str, dict] = {
    "openai": {
        "default_model": "gpt-4o-mini",
        "prefix": "openai",
        "key_env": "OPENAI_API_KEY",
        "label": "OpenAI",
        "schema_mode": "schema",
    },
    "gemini": {
        "default_model": "gemini-2.5-flash",
        "prefix": "gemini",
        "key_env": "GEMINI_API_KEY",
        "label": "Google Gemini",
        "schema_mode": "schema",
    },
    "deepseek": {
        "default_model": "deepseek-chat",
        "prefix": "deepseek",
        "key_env": "DEEPSEEK_API_KEY",
        "label": "DeepSeek",
        "schema_mode": "json_object",
    },
}

SUPPORTED = ", ".join(PROVIDERS)


@dataclass
class LLMConfig:
    provider: str           # normalized provider key, e.g. "gemini"
    label: str              # human-facing name, e.g. "Google Gemini"
    model: str              # LiteLLM model string, e.g. "gemini/gemini-2.5-flash"
    api_key: str | None
    is_ready: bool          # True only when provider is valid AND key is present
    error: str | None       # why it is not ready (for the UI), else None
    schema_mode: str = "json_object"  # "schema" | "json_object" (see PROVIDERS)


def _litellm_model(prefix: str, model_name: str) -> str:
    """Build the LiteLLM model string, tolerating a user-supplied full path."""
    # If the override already carries a routing prefix (contains "/"), trust it.
    if "/" in model_name:
        return model_name
    return f"{prefix}/{model_name}"


def get_active_config() -> LLMConfig:
    """Resolve the active provider from the environment. Never raises."""
    provider = (os.environ.get("LLM_PROVIDER") or "").strip().lower()

    if not provider:
        return LLMConfig(
            "", "", "", None, False,
            f"LLM_PROVIDER is not set. Set it to one of: {SUPPORTED}.",
        )
    if provider not in PROVIDERS:
        return LLMConfig(
            provider, provider, "", None, False,
            f"Unknown LLM_PROVIDER '{provider}'. Supported: {SUPPORTED}.",
        )

    spec = PROVIDERS[provider]
    model_name = (os.environ.get("LLM_MODEL") or "").strip() or spec["default_model"]
    model = _litellm_model(spec["prefix"], model_name)
    api_key = os.environ.get(spec["key_env"])

    if not api_key:
        return LLMConfig(
            provider, spec["label"], model, None, False,
            f"{spec['key_env']} is not set for provider '{provider}'. "
            f"Add it to .env.local.",
        )

    return LLMConfig(
        provider, spec["label"], model, api_key, True, None, spec["schema_mode"]
    )


__all__ = ["LLMConfig", "PROVIDERS", "SUPPORTED", "get_active_config"]

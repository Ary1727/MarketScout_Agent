import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


SUPPORTED_COUNTRIES = {
    "gb": "GBP",
    "us": "USD",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "za": "ZAR",
    "br": "BRL",
    "it": "EUR",
    "at": "EUR",
    "es": "EUR",
    "ch": "CHF",
    "mx": "MXN",
    "be": "EUR",
}

DEFAULT_COUNTRY = os.getenv("SCOUT_DEFAULT_COUNTRY", "us").lower()

MIN_POSTINGS = _int("SCOUT_MIN_POSTINGS", 25)
MAX_BROADEN = 2
MAX_CLARIFY_ROUNDS = 2
MAX_TOOL_ROUNDS = 4
MAX_TOOL_CALLS = 10
BATCH_SIZE = _int("SCOUT_BATCH_SIZE", 40)
MAX_ANALYSED = _int("SCOUT_MAX_ANALYSED", 600)
DEFAULT_TARGET = _int("SCOUT_TARGET_POSTINGS", 150)

HIGH_N = 30
MEDIUM_N = 10
SALARY_DISCLOSURE_FLOOR = 0.30

PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
DEFAULT_MODELS = {
    "anthropic": ("claude-sonnet-5-5", "claude-haiku-5-5"),
    "openai": ("gpt-4o", "gpt-4o-mini"),
    "google_genai": ("gemini-2.5-flash", "gemini-2.5-flash-lite"),
}
KEY_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
}


def model_names() -> tuple[str, str | None]:
    provider = "google_genai" if PROVIDER in ("google", "gemini") else PROVIDER
    primary, fallback = DEFAULT_MODELS.get(provider, ("", ""))
    return (
        os.getenv("LLM_MODEL") or primary,
        os.getenv("LLM_FALLBACK_MODEL") or fallback or None,
    )


def provider_name() -> str:
    return "google_genai" if PROVIDER in ("google", "gemini") else PROVIDER

"""Central settings for CiteSure.

Everything is read from environment variables (or a local .env file), so the
same code runs on a laptop, in CI and on Streamlit Community Cloud.

The app has two modes:

* demo mode  - no API keys needed. Retrieval is a small BM25 index over the
               bundled sample corpus, the generator is a deterministic stub,
               the judges are heuristics, and traces are kept in a local event
               log (runs/events.jsonl). Use it to see how every piece fits.
* live mode  - turned on when OPENAI_API_KEY is set (and CITESURE_MODE is not
               forced to "demo"). Uses OpenAI for answers and judges, Qdrant for
               retrieval when an index exists, and Langfuse for tracing when its
               keys are set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # python-dotenv is optional; real env vars always win
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str = "") -> str:
    """Read an env var, falling back to Streamlit secrets when deployed."""
    value = os.getenv(name)
    if value:
        return value
    try:  # Streamlit Community Cloud keeps secrets in st.secrets
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class Settings:
    app_version: str = field(default_factory=lambda: _env("CITESURE_APP_VERSION", "v2"))
    mode_override: str = field(default_factory=lambda: _env("CITESURE_MODE", "auto"))
    environment: str = field(default_factory=lambda: _env("CITESURE_ENV", "local"))

    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    app_model: str = field(default_factory=lambda: _env("CITESURE_APP_MODEL", "gpt-4.1-mini"))
    judge_model: str = field(default_factory=lambda: _env("CITESURE_JUDGE_MODEL", "gpt-4.1"))
    embedding_model: str = field(
        default_factory=lambda: _env("CITESURE_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    langfuse_public_key: str = field(default_factory=lambda: _env("LANGFUSE_PUBLIC_KEY"))
    langfuse_secret_key: str = field(default_factory=lambda: _env("LANGFUSE_SECRET_KEY"))
    langfuse_host: str = field(
        default_factory=lambda: _env("LANGFUSE_HOST", "https://cloud.langfuse.com")
    )

    qdrant_path: Path = field(
        default_factory=lambda: ROOT / _env("CITESURE_QDRANT_PATH", "data/qdrant")
    )
    qdrant_collection: str = field(
        default_factory=lambda: _env("CITESURE_QDRANT_COLLECTION", "citesure_chunks")
    )

    corpus_path: Path = field(
        default_factory=lambda: ROOT / _env("CITESURE_CORPUS", "data/sample_corpus.jsonl")
    )
    golden_path: Path = ROOT / "data" / "golden.jsonl"
    judge_labels_path: Path = ROOT / "data" / "judge_labels.jsonl"
    runs_dir: Path = field(default_factory=lambda: ROOT / _env("CITESURE_RUNS_DIR", "runs"))

    @property
    def live(self) -> bool:
        if self.mode_override == "demo":
            return False
        if self.mode_override == "live":
            return True
        return bool(self.openai_api_key)

    @property
    def mode(self) -> str:
        return "live" if self.live else "demo"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def events_path(self) -> Path:
        return self.runs_dir / "events.jsonl"


def get_settings() -> Settings:
    return Settings()


# Launch bars: one per user harm. These are the numbers the CI gate enforces.
# They are examples to agree with the team, not industry standards.
LAUNCH_BARS: dict[str, float] = {
    "citation_format": 1.00,
    "citation_exists": 1.00,
    "number_fidelity": 0.95,
    "citation_support": 0.90,
    "abstention": 0.90,
    "answer_correctness": 0.80,
    "recall_at_k": 0.85,
    "tool_selection": 0.95,
    "tool_args": 1.00,
    "tool_success": 0.98,
    "tool_result_used": 0.90,
    "tool_efficiency": 0.90,
}

# Plain-language description of each check, shown in the UI.
CHECK_DESCRIPTIONS: dict[str, str] = {
    "citation_format": "Every factual sentence ends with a tag like [P03:c02]",
    "citation_exists": "Every cited chunk was actually retrieved (no made-up sources)",
    "number_fidelity": "Every number in the answer appears in the chunk it cites",
    "citation_support": "The cited chunk really says what the sentence claims (judge)",
    "abstention": "Says 'the papers don't say' only when they really don't (judge)",
    "answer_correctness": "The answer contains the expected key facts",
    "recall_at_k": "The gold evidence chunk reached the model at all",
    "tool_selection": "The agent called the tools the question needs (e.g. calculator for a difference)",
    "tool_args": "Tool arguments were valid and tools returned the expected values",
    "tool_success": "Every tool call ran without an error",
    "tool_result_used": "Every tool result shows up in the answer (nothing called and ignored)",
    "tool_efficiency": "No unneeded, repeated or excess tool calls (latency and cost)",
}

MIN_SLICE_PASS_RATE = 0.70

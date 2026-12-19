"""Langfuse tracing, wrapped so the app never breaks because of it.

With LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY set, every question becomes
one Langfuse trace with a span per pipeline step (retrieve, generate, check),
tagged with the app version and environment. Without the keys, every call
here is a no-op and the local event log (app/events.py) is the trace.

Written against the Langfuse Python SDK v3+ (OpenTelemetry based):
start_as_current_observation, propagate_attributes, create_score and
get_trace_url. If a future SDK renames something, tracing turns itself off
and logs a warning instead of failing the user's request.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Iterator

from app.config import get_settings

log = logging.getLogger("citesure.tracing")

_client = None
_client_failed = False


def get_langfuse():
    """Return a Langfuse client, or None when tracing is off."""
    global _client, _client_failed
    settings = get_settings()
    if not settings.langfuse_enabled or _client_failed:
        return None
    if _client is None:
        try:
            from langfuse import Langfuse

            _client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                environment=settings.environment,
                release=settings.app_version,
            )
        except Exception as exc:  # pragma: no cover - depends on env
            log.warning("Langfuse disabled: %s", exc)
            _client_failed = True
            return None
    return _client


class RunTrace:
    """Handle for one traced run. Safe to use when Langfuse is off."""

    def __init__(self, root: Any | None, client: Any | None):
        self._root = root
        self._client = client

    @property
    def trace_id(self) -> str | None:
        return getattr(self._root, "trace_id", None) if self._root else None

    @property
    def url(self) -> str | None:
        if not (self._client and self.trace_id):
            return None
        try:
            return self._client.get_trace_url(trace_id=self.trace_id)
        except Exception:
            return None

    @contextlib.contextmanager
    def step(self, name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        """A child span for one pipeline node."""
        if not self._client:
            yield None
            return
        try:
            cm = self._client.start_as_current_observation(name=name, as_type=as_type, **kwargs)
        except Exception as exc:
            log.warning("span %s not created: %s", name, exc)
            yield None
            return
        with cm as span:
            yield span

    def update(self, **kwargs: Any) -> None:
        if self._root is not None:
            try:
                self._root.update(**kwargs)
            except Exception as exc:
                log.warning("trace update failed: %s", exc)

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        score_trace(self.trace_id, name, value, comment)


@contextlib.contextmanager
def trace_run(question: str, session_id: str | None, user_id: str | None = None) -> Iterator[RunTrace]:
    """Open the root trace for one question."""
    settings = get_settings()
    client = get_langfuse()
    if client is None:
        yield RunTrace(None, None)
        return
    try:
        from langfuse import propagate_attributes

        attrs = propagate_attributes(
            session_id=session_id,
            user_id=user_id,
            version=settings.app_version,
            tags=[f"app_version:{settings.app_version}", f"mode:{settings.mode}"],
            trace_name="citesure-answer",
        )
        root_cm = client.start_as_current_observation(
            name="citesure-answer", as_type="agent", input={"question": question}
        )
    except Exception as exc:
        log.warning("trace not started: %s", exc)
        yield RunTrace(None, None)
        return
    with attrs, root_cm as root:
        yield RunTrace(root, client)


def score_trace(trace_id: str | None, name: str, value: float, comment: str | None = None) -> None:
    """Attach a score (eval result or user feedback) to a trace."""
    client = get_langfuse()
    if not (client and trace_id):
        return
    try:
        client.create_score(trace_id=trace_id, name=name, value=float(value), comment=comment)
    except Exception as exc:
        log.warning("score %s not sent: %s", name, exc)


def flush() -> None:
    client = get_langfuse()
    if client:
        try:
            client.flush()
        except Exception:
            pass

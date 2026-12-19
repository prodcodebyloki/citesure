"""Retrieval: find the chunks most likely to answer a question.

Demo mode uses a tiny BM25 index in pure Python over data/sample_corpus.jsonl,
so it runs anywhere. Live mode uses Qdrant (local mode, on disk) with OpenAI
embeddings once you have run `make ingest`; if the Qdrant index is missing it
falls back to BM25 and says so in the trace.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from app.config import Settings, get_settings
from app.schema import Chunk, RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = set(
    "a an and are as at be by did do does for from has have how in is it its of on or "
    "than that the their this to was were what when which who why with paper papers "
    "study studies sample".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@lru_cache(maxsize=4)
def load_corpus(path: str) -> tuple[Chunk, ...]:
    chunks = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return tuple(chunks)


def corpus(settings: Settings | None = None) -> tuple[Chunk, ...]:
    settings = settings or get_settings()
    return load_corpus(str(settings.corpus_path))


def source_text(c: Chunk) -> str:
    """What a citation to this chunk vouches for: its paper id, title and text."""
    return f"{c.paper_id} {c.paper_title}. {c.text}"


def chunk_by_id(chunk_id: str, settings: Settings | None = None) -> Chunk | None:
    for c in corpus(settings):
        if c.chunk_id == chunk_id:
            return c
    return None


class BM25:
    def __init__(self, chunks: tuple[Chunk, ...], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # Title and section words help short questions find the right paper.
        self.docs = [tokenize(f"{c.paper_title} {c.section} {c.text}") for c in chunks]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        out = []
        for rank, (s, i) in enumerate(scored[:k], 1):
            out.append(RetrievedChunk(**self.chunks[i].model_dump(), score=round(s, 3), rank=rank))
        return out


@lru_cache(maxsize=4)
def _bm25(path: str) -> BM25:
    return BM25(load_corpus(path))


def retrieve(question: str, k: int, settings: Settings | None = None) -> tuple[list[RetrievedChunk], str]:
    """Return (chunks, backend name)."""
    settings = settings or get_settings()
    if settings.live and settings.qdrant_path.exists():
        try:
            return _qdrant_search(question, k, settings), "qdrant"
        except Exception as exc:  # fall back, but make it visible
            return _bm25(str(settings.corpus_path)).search(question, k), f"bm25 (qdrant failed: {exc})"
    return _bm25(str(settings.corpus_path)).search(question, k), "bm25"


def _qdrant_search(question: str, k: int, settings: Settings) -> list[RetrievedChunk]:
    from openai import OpenAI
    from qdrant_client import QdrantClient

    vec = (
        OpenAI(api_key=settings.openai_api_key)
        .embeddings.create(model=settings.embedding_model, input=question)
        .data[0]
        .embedding
    )
    client = QdrantClient(path=str(settings.qdrant_path))
    hits = client.query_points(settings.qdrant_collection, query=vec, limit=k).points
    return [
        RetrievedChunk(**h.payload, score=round(float(h.score), 3), rank=r)
        for r, h in enumerate(hits, 1)
    ]

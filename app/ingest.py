"""Ingest real papers: PDFs -> chunks -> corpus file (+ Qdrant index in live mode).

    1. Put open-access PDFs in data/papers/ named by paper id, e.g. P01.pdf, P02.pdf
       (and list them in data/papers.csv with arXiv id, title and licence).
    2. python -m app.ingest --strategy v2            # section-aware 400-token chunks
       python -m app.ingest --strategy v1            # fixed 1,000-token chunks
    3. Point the app at the result in .env: CITESURE_CORPUS=data/corpus_v2.jsonl

The corpus file always works with BM25 (no keys). With OPENAI_API_KEY set,
chunks are also embedded and written to Qdrant in local mode (data/qdrant/),
which the retriever then prefers.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from app.config import ROOT, get_settings

PAPERS_DIR = ROOT / "data" / "papers"
SECTION_MAP = [
    (re.compile(r"^(abstract|introduction)\b", re.I), "abstract"),
    (re.compile(r"^(methods?|methodology|approach|model|setup|experimental setup|data)\b", re.I), "methods"),
    (re.compile(r"^(experiments?|results?|evaluation|analysis)\b", re.I), "results"),
    (re.compile(r"^(discussion|conclusions?|limitations?|future work)\b", re.I), "discussion"),
]
HEADING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?([A-Z][A-Za-z &-]{2,40})\s*$")
WORDS_PER_TOKEN = 0.75


def pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section, text) blocks by spotting headings line by line."""
    sections: list[tuple[str, list[str]]] = [("abstract", [])]
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            for rx, name in SECTION_MAP:
                if rx.match(m.group(1).strip()):
                    sections.append((name, []))
                    break
            else:
                sections[-1][1].append(line)
        else:
            sections[-1][1].append(line)
    return [(name, " ".join(" ".join(lines).split())) for name, lines in sections if lines]


def windows(words: list[str], size: int, overlap: int) -> list[str]:
    out, step = [], max(size - overlap, 1)
    for start in range(0, len(words), step):
        chunk = words[start : start + size]
        if chunk:
            out.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return out


def chunk_paper(paper_id: str, title: str, text: str, strategy: str) -> list[dict]:
    chunks = []
    if strategy == "v1":  # fixed 1,000-token windows, headings ignored
        size = int(1000 * WORDS_PER_TOKEN)
        blocks = [("unknown", w) for w in windows(text.split(), size, 0)]
    else:  # section-aware 400-token windows with 50-token overlap, never crossing a heading
        size, overlap = int(400 * WORDS_PER_TOKEN), int(50 * WORDS_PER_TOKEN)
        blocks = [(sec, w) for sec, body in split_sections(text) for w in windows(body.split(), size, overlap)]
    for i, (sec, body) in enumerate(blocks, 1):
        chunks.append({"chunk_id": f"{paper_id}:c{i:02d}", "paper_id": paper_id, "paper_title": title,
                       "section": sec, "text": body})
    return chunks


def load_titles() -> dict[str, str]:
    path = ROOT / "data" / "papers.csv"
    with path.open(encoding="utf-8") as fh:
        return {r["paper_id"]: r["title"] for r in csv.DictReader(fh)}


def build_qdrant(chunks: list[dict]) -> None:
    from openai import OpenAI
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    s = get_settings()
    oa = OpenAI(api_key=s.openai_api_key)
    vectors = []
    for i in range(0, len(chunks), 64):
        batch = chunks[i : i + 64]
        resp = oa.embeddings.create(model=s.embedding_model, input=[c["text"] for c in batch])
        vectors.extend(d.embedding for d in resp.data)
    client = QdrantClient(path=str(s.qdrant_path))
    if client.collection_exists(s.qdrant_collection):
        client.delete_collection(s.qdrant_collection)
    client.create_collection(s.qdrant_collection, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
    client.upsert(s.qdrant_collection, points=[PointStruct(id=i, vector=v, payload=c) for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["v1", "v2"], default="v2")
    args = p.parse_args()
    pdfs = sorted(PAPERS_DIR.glob("P*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {PAPERS_DIR}. Add P01.pdf, P02.pdf... and list them in data/papers.csv.")
    titles = load_titles()
    chunks = []
    for pdf in pdfs:
        pid = pdf.stem
        chunks.extend(chunk_paper(pid, titles.get(pid, pid), pdf_text(pdf), args.strategy))
    out = ROOT / "data" / f"corpus_{args.strategy}.jsonl"
    out.write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    print(f"{len(pdfs)} papers -> {len(chunks)} chunks -> {out.relative_to(ROOT)}")
    if get_settings().live:
        build_qdrant(chunks)
        print("Embedded and indexed in Qdrant (local mode).")
    print(f"Set CITESURE_CORPUS=data/{out.name} in .env to use it.")


if __name__ == "__main__":
    main()

"""SOP retrieval. Local BM25 over docs/sops (MVP) or Azure AI Search Free tier.

Chunks = one `##` section per chunk, id `<file-stem>#<section-slug>`. The verifier only
accepts citations whose chunk_id was actually returned by this retriever in the run.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List

from src.common import config
from src.common.resilience import retry

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from has in is it of on or that the this to with when within any not".split())


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str


def _tokens(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load_chunks(sop_dir: Path = config.SOP_DIR) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(sop_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        doc_title, section, buf = path.stem, None, []
        for line in path.read_text(encoding="utf-8").splitlines() + ["## __end__"]:
            if line.startswith("# "):
                doc_title = line[2:].strip()
            elif line.startswith("## "):
                if section and buf:
                    chunks.append(Chunk(f"{path.stem}#{_slug(section)}", f"{doc_title} — {section}", "\n".join(buf).strip()))
                section, buf = line[3:].strip(), []
            elif section:
                buf.append(line)
    return chunks


class LocalBM25:
    def __init__(self, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(_tokens(c.title + " " + c.text)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 3) -> List[dict]:
        q = _tokens(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = sum(
                self.idf.get(t, 0) * d[t] * (self.k1 + 1) / (d[t] + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
                for t in q
                if t in d
            )
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [
            {"chunk_id": self.chunks[i].chunk_id, "title": self.chunks[i].title, "text": self.chunks[i].text, "score": round(s, 3)}
            for s, i in scored[:top_k]
        ]


class AzureSearchRetriever:  # pragma: no cover - needs a live Azure AI Search index
    """Hybrid (keyword + vector) search. Index fields: chunk_id (key), title, text, text_vector."""

    def __init__(self) -> None:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient

        self.client = SearchClient(config.AZURE_SEARCH_ENDPOINT, config.AZURE_SEARCH_INDEX, AzureKeyCredential(config.AZURE_SEARCH_KEY))

    @retry(attempts=3)
    def search(self, query: str, top_k: int = 3) -> List[dict]:
        res = self.client.search(search_text=query, top=top_k, select=["chunk_id", "title", "text"])
        return [{"chunk_id": r["chunk_id"], "title": r["title"], "text": r["text"], "score": r["@search.score"]} for r in res]


@lru_cache(maxsize=1)
def get_retriever():
    if config.RETRIEVER_BACKEND == "azure":
        return AzureSearchRetriever()
    return LocalBM25(load_chunks())

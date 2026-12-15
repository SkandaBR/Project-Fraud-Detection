"""policy-mcp: Hybrid retrieval (BM25 + dense vector + RRF) with grading, query rewrite, and abstention."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
from mcp.server.mcpserver import MCPServer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from nbfc_assistant.policy_corpus import POLICY_CHUNKS, PolicyChunk, RBI_VERIFICATION_NOTE

mcp = MCPServer("policy-mcp")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is",
    "it", "of", "on", "or", "should", "that", "the", "this", "to", "what", "when", "with",
}

_REWRITE_EXPANSIONS = [
    # Rewrite 1: normalize signals / acronyms
    {
        "new payee": "new beneficiary added within 24 hours",
        "beneficiary": "payee new beneficiary high amount",
        "device": "new device swap account takeover odd hour",
        "velocity": "velocity burst rapid outbound transfers 1 hour",
        "mule": "mule fan-in inbound senders str fiu-ind",
        "travel": "impossible travel genuine travel city speed",
        "rbi": "RBI NBFC Fraud Risk Management Directions 2026 FMR-1 SCBMF",
        "timeline": "FMR-1 reporting timelines 7 days escalation",
        "precedent": "legitimate precedent established payee release",
    },
    # Rewrite 2: compliance & playbook terms
    {
        "takeover": "new device odd-hour credential compromise PLAYBOOK-02",
        "high": "new beneficiary high amount spike PLAYBOOK-01",
        "night": "odd-hour round amount night-shift regular PLAYBOOK-05",
        "report": "RBI FMR-1 STR FIU-IND I4C reporting timelines escalation",
        "approve": "natural justice human sign-off audit trail",
    },
]


def _tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9\-]+", text.lower()) if len(t) >= 2 and t not in _STOPWORDS]


class HybridPolicyIndex:
    """In-memory BM25 + TF-IDF/SVD vector index fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: List[PolicyChunk]):
        self.chunks = chunks
        self._docs_tokens = [_tokens(f"{c.policy_id} {c.title} {c.text}") for c in chunks]
        self._doc_freqs: Counter[str] = Counter()
        for toks in self._docs_tokens:
            for t in set(toks):
                self._doc_freqs[t] += 1
        self._avgdl = sum(len(t) for t in self._docs_tokens) / max(len(self._docs_tokens), 1)

        corpus_texts = [f"{c.policy_id} {c.title} {c.text}" for c in chunks]
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
        tfidf_mat = self._tfidf.fit_transform(corpus_texts)
        n_comp = max(2, min(10, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self._doc_vecs = normalize(self._svd.fit_transform(tfidf_mat))

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> List[float]:
        q_toks = _tokens(query)
        n_docs = len(self.chunks)
        scores = [0.0] * n_docs
        if not q_toks:
            return scores
        for i, doc_toks in enumerate(self._docs_tokens):
            tf = Counter(doc_toks)
            dl = len(doc_toks)
            s = 0.0
            for qt in q_toks:
                if qt not in tf:
                    continue
                df = self._doc_freqs.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                freq = tf[qt]
                s += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avgdl))
            scores[i] = s
        return scores

    def _vector_scores(self, query: str) -> List[float]:
        q_tfidf = self._tfidf.transform([query])
        if q_tfidf.nnz == 0:
            return [0.0] * len(self.chunks)
        q_vec = normalize(self._svd.transform(q_tfidf))[0]
        sims = self._doc_vecs @ q_vec
        return [float(x) for x in sims]

    def search_once(self, query: str, top_k: int = 3) -> Tuple[List[Dict[str, Any]], str]:
        bm25 = self._bm25_scores(query)
        vec = self._vector_scores(query)
        q_toks = set(_tokens(query))

        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(sorted(range(len(self.chunks)), key=lambda i: bm25[i], reverse=True))}
        vec_ranks = {idx: rank + 1 for rank, idx in enumerate(sorted(range(len(self.chunks)), key=lambda i: vec[i], reverse=True))}

        rrf_k = 60.0
        combined = []
        for i, chunk in enumerate(self.chunks):
            rrf = (1.0 / (rrf_k + bm25_ranks[i])) + (1.0 / (rrf_k + vec_ranks[i]))
            overlap = len(q_toks & set(self._docs_tokens[i]))
            combined.append((rrf, bm25[i], vec[i], overlap, chunk))

        combined.sort(key=lambda x: x[0], reverse=True)
        top = combined[:top_k]

        best_bm25 = top[0][1] if top else 0.0
        best_vec = top[0][2] if top else 0.0
        best_overlap = top[0][3] if top else 0
        grade = "good" if (best_overlap >= 1 and (best_bm25 >= 1.1 or best_vec >= 0.45)) else "weak"

        results = [
            {
                "policy_id": c.policy_id,
                "title": c.title,
                "source": c.source,
                "text": c.text,
                "rrf_score": round(rrf, 5),
                "bm25_score": round(b_sc, 4),
                "vector_score": round(v_sc, 4),
                "term_overlap": overlap,
            }
            for rrf, b_sc, v_sc, overlap, c in top
        ]
        return results, grade


_INDEX = HybridPolicyIndex(POLICY_CHUNKS)


def _rewrite_query(query: str, attempt: int) -> str:
    q_low = query.lower()
    if attempt == 1:
        additions = [v for k, v in _REWRITE_EXPANSIONS[0].items() if k in q_low]
        return f"{query} {' '.join(additions)}" if additions else query
    if attempt == 2:
        additions = [v for k, v in _REWRITE_EXPANSIONS[1].items() if k in q_low]
        return f"{query} {' '.join(additions)}" if additions else query
    # Attempt 3: strip stopwords and keep only content tokens from the user's query
    toks = _tokens(query)
    return " ".join(toks) if toks else query


@mcp.tool()
def search_policy(query: str, top_k: int = 3) -> str:
    """Hybrid BM25+vector RRF search over fraud playbook and RBI 2026 notes, with grading, up to 3 rewrites, and abstention."""
    k = max(1, min(int(top_k), 5))
    tried_queries = [query]
    results, grade = _INDEX.search_once(query, top_k=k)

    if grade == "weak":
        for attempt in (1, 2, 3):
            rewritten = _rewrite_query(query, attempt)
            tried_queries.append(rewritten)
            cand_results, cand_grade = _INDEX.search_once(rewritten, top_k=k)
            if cand_grade == "good":
                results, grade = cand_results, cand_grade
                break

    abstained = grade == "weak"
    payload = {
        "query": query,
        "tried_queries": tried_queries,
        "attempts": len(tried_queries),
        "grade": grade,
        "abstained": abstained,
        "rbi_notice": RBI_VERIFICATION_NOTE,
        "results": [] if abstained else results,
        "message": (
            "ABSTAIN: No strong policy match after 3 query rewrites; do not invent citations."
            if abstained
            else "Retrieved policy references via hybrid BM25 + vector RRF."
        ),
    }
    return json.dumps(payload, indent=2)


if __name__ == "__main__":
    mcp.run()

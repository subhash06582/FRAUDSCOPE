"""Lexical BM25 baseline retriever for RQ2 empirical comparison."""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from fraudscope.config import GATE_G3_SIMILARITY_THRESHOLD, RETRIEVAL_TOP_K
from fraudscope.schemas.retrieval import PrecedentMatch, RetrievalResult

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25PrecedentRetriever:
    """BM25Okapi lexical search baseline over closed historical investigation cases."""

    def __init__(self, archive_df: pd.DataFrame) -> None:
        self.archive_df = archive_df.reset_index(drop=True)
        self.tokenized_corpus = [
            _tokenize(text) for text in self.archive_df["narrative_summary"].astype(str)
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(
        self,
        query_case_id: str,
        query_text: str,
        *,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> RetrievalResult:
        """Retrieve top-K lexical matches via BM25Okapi."""
        t0 = time.perf_counter()
        q_tokens = _tokenize(query_text)
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        max_raw = float(np.max(scores)) if len(scores) > 0 and np.max(scores) > 0 else 1.0
        top_indices = np.argsort(scores)[::-1][:top_k]

        matches: list[PrecedentMatch] = []
        for rank_idx, row_idx in enumerate(top_indices, start=1):
            row = self.archive_df.iloc[int(row_idx)]
            norm_score = float(np.clip(scores[int(row_idx)] / max(max_raw, 1e-6), 0.0, 1.0))
            matches.append(
                PrecedentMatch(
                    rank=rank_idx,
                    case_id=str(row["case_id"]),
                    typology=str(row["typology"]),
                    channel=str(row["channel"]),
                    amount_usd=float(row["amount_usd"]),
                    confirmed_fraud=bool(int(row["is_fraud"]) == 1),
                    resolution=str(row["resolution"]),
                    similarity_score=round(norm_score, 4),
                    narrative_summary=str(row["narrative_summary"]),
                )
            )

        max_sim = max((m.similarity_score for m in matches), default=0.0)
        mean_sim = float(np.mean([m.similarity_score for m in matches])) if matches else 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResult(
            query_case_id=query_case_id,
            retriever_backend="bm25_lexical",
            top_k=top_k,
            precedents=matches,
            max_sim_score=round(max_sim, 4),
            mean_sim_score=round(mean_sim, 4),
            gate_g3_triggered=max_sim < GATE_G3_SIMILARITY_THRESHOLD,
            disclaimer_flag="Low-Precedent Support" if max_sim < GATE_G3_SIMILARITY_THRESHOLD else None,
            latency_ms=round(elapsed_ms, 3),
        )

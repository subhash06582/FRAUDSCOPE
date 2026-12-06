"""Agent 3: ChromaDB + all-MiniLM-L6-v2 (384-d) Dense Precedent Retrieval with Gate G3."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from fraudscope.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    GATE_G3_SIMILARITY_THRESHOLD,
    RETRIEVAL_TOP_K,
)
from fraudscope.schemas.retrieval import PrecedentMatch, RetrievalResult


def format_alert_query_text(row: dict[str, Any], predicted_typology: str | None = None) -> str:
    """Build a leakage-free structured alert context query for dense semantic retrieval."""
    signals: list[str] = []
    if int(row.get("failed_login_attempts_24h", 0)) >= 3 or bool(row.get("password_reset_within_24h", False)):
        signals.append(
            f"multiple failed sign-in attempts ({int(row.get('failed_login_attempts_24h', 0))}) "
            "and credential authentication reset"
        )
    if bool(row.get("is_new_device", False)) or bool(row.get("emulator_or_rooted", False)):
        signals.append("unfamiliar or rooted endpoint device switch")
    if bool(row.get("is_vpn_or_proxy", False)) or float(row.get("geo_velocity_kmh", 0.0)) > 500.0:
        signals.append(
            f"anomalous IP geolocation jump ({row.get('ip_country')} exit vs {row.get('device_country')} device)"
        )
    if bool(row.get("scam_call_indicator", False)) or bool(row.get("payee_changed_within_1h", False)):
        signals.append(
            "recent payee modification with suspected social engineering phone contact and verified primary device"
        )
    if int(row.get("inbound_fan_in_24h", 0)) >= 4 or int(row.get("shared_device_count", 0)) >= 1:
        signals.append(
            f"multi-sender fan-in ({int(row.get('inbound_fan_in_24h', 0))} inbound) "
            f"and shared device ring ({int(row.get('shared_device_count', 0))} links)"
        )
    if (not bool(row.get("card_present_flag", True))) and int(row.get("cvv_mismatch_count_24h", 0)) >= 1:
        signals.append(
            f"remote e-commerce checkout with {int(row.get('cvv_mismatch_count_24h', 0))} CVV mismatches "
            f"and high merchant risk ({float(row.get('mcc_risk_score', 0.0)):.2f})"
        )
    if not signals:
        signals.append("routine behavioral deviation cleared or benign customer velocity check")

    typ_hint = f" Suspected category: {predicted_typology}." if predicted_typology else ""
    return (
        f"Banking alert on {row.get('channel')} channel for ${float(row.get('amount_usd', 0.0)):,.2f}.{typ_hint} "
        f"Telemetry indicators: {'; '.join(signals)}."
    )


class DensePrecedentRetriever:
    """Persistent ChromaDB vector index using local all-MiniLM-L6-v2 (384-d) embeddings."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        collection_name: str = CHROMA_COLLECTION_NAME,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.chroma_dir = chroma_dir or CHROMA_DIR
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(self, archive_df: pd.DataFrame, reset: bool = True) -> dict[str, Any]:
        """Encode and index closed historical investigation cases into ChromaDB."""
        if reset:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        texts = archive_df["narrative_summary"].astype(str).tolist()
        ids = archive_df["case_id"].astype(str).tolist()

        t0 = time.perf_counter()
        embeddings = self.encoder.encode(
            texts,
            batch_size=128,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0
        per_narrative_ms = encode_ms / max(len(texts), 1)

        metadatas = [
            {
                "typology": str(row["typology"]),
                "channel": str(row["channel"]),
                "amount_usd": float(row["amount_usd"]),
                "confirmed_fraud": bool(int(row["is_fraud"]) == 1),
                "resolution": str(row["resolution"]),
                "sub_pattern": str(row.get("sub_pattern", "")),
                "step": int(row["step"]),
            }
            for _, row in archive_df.iterrows()
        ]

        # Upsert in chunks for ChromaDB batch safety
        chunk_size = 500
        for start in range(0, len(ids), chunk_size):
            end = start + chunk_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=metadatas[start:end],
            )

        return {
            "indexed_cases": len(ids),
            "embedding_dim": int(embeddings.shape[1]),
            "total_encode_ms": round(encode_ms, 2),
            "per_narrative_encode_ms": round(per_narrative_ms, 3),
        }

    def retrieve(
        self,
        query_case_id: str,
        query_text: str,
        *,
        top_k: int = RETRIEVAL_TOP_K,
        typology_filter: str | None = None,
        channel_filter: str | None = None,
    ) -> RetrievalResult:
        """Execute metadata-filtered cosine similarity search with Gate G3 check."""
        t0 = time.perf_counter()
        q_emb = self.encoder.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

        where_clauses: list[dict[str, Any]] = []
        if typology_filter and typology_filter != "UNCLASSIFIED":
            where_clauses.append({"typology": typology_filter})
        if channel_filter:
            where_clauses.append({"channel": channel_filter})

        where: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        # Fallback expansion if filtered query returns too few results
        if where is not None and len(res["ids"][0]) < top_k:
            res = self.collection.query(
                query_embeddings=[q_emb],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

        matches: list[PrecedentMatch] = []
        ids_list = res["ids"][0]
        docs_list = res["documents"][0]
        metas_list = res["metadatas"][0]
        dists_list = res["distances"][0]

        for rank_idx, (cid, doc, meta, dist) in enumerate(
            zip(ids_list, docs_list, metas_list, dists_list), start=1
        ):
            # Chroma cosine distance = 1 - cosine_similarity
            sim = float(np.clip(1.0 - float(dist), 0.0, 1.0))
            matches.append(
                PrecedentMatch(
                    rank=rank_idx,
                    case_id=str(cid),
                    typology=str(meta["typology"]),
                    channel=str(meta["channel"]),
                    amount_usd=float(meta["amount_usd"]),
                    confirmed_fraud=bool(meta["confirmed_fraud"]),
                    resolution=str(meta["resolution"]),
                    similarity_score=round(sim, 4),
                    narrative_summary=str(doc),
                )
            )

        max_sim = max((m.similarity_score for m in matches), default=0.0)
        mean_sim = float(np.mean([m.similarity_score for m in matches])) if matches else 0.0
        g3_triggered = max_sim < GATE_G3_SIMILARITY_THRESHOLD
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResult(
            query_case_id=query_case_id,
            retriever_backend="chromadb_minilm_filtered" if where else "chromadb_minilm_unfiltered",
            top_k=top_k,
            precedents=matches,
            max_sim_score=round(max_sim, 4),
            mean_sim_score=round(mean_sim, 4),
            gate_g3_triggered=g3_triggered,
            disclaimer_flag="Low-Precedent Support" if g3_triggered else None,
            latency_ms=round(elapsed_ms, 3),
        )

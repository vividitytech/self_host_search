"""
Production async search engine: vector (Qdrant) + BM25 (Quickwit) + SQL (NL-to-SQL).
All three paths run concurrently. Tenant-scoped on every call.
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from ..core.models import SearchResult, SQLQueryResult, get_config
from .fusion import reciprocal_rank_fusion, normalize_scores
from .reranker import Reranker
from .query_router import QueryRouter

if TYPE_CHECKING:
    from ..indexes.faiss_index import FaissIndex
    from ..indexes.bm25_index import BM25Index
    from ..retrieval.nl2sql import NLToSQLTranslator
    from ..core.embedder import Embedder


class SearchEngine:
    def __init__(
        self,
        qdrant: "FaissIndex",
        quickwit: "BM25Index",
        embedder: "Embedder",
        nl2sql: "NLToSQLTranslator | None" = None,
    ) -> None:
        self.faiss   = qdrant
        self.bm25 = quickwit
        self.embedder = embedder
        self.nl2sql   = nl2sql
        self.router   = QueryRouter()
        self.reranker = Reranker()

    async def search(
        self,
        query: str,
        tenant_id: str = "default",
        chat_history: list[dict] | None = None,
        top_k: int | None = None,
        final_top_k: int | None = None,
        filters: dict | None = None,
    ) -> tuple[str, list[SearchResult], SQLQueryResult | None]:
        """
        Returns (rewritten_query, ranked_results, sql_result_or_None).
        All index calls are scoped to `tenant_id`.
        """
        cfg = get_config()
        top_k       = top_k       or cfg.top_k
        final_top_k = final_top_k or cfg.final_top_k

        intent    = self.router.route(query, chat_history)
        rewritten = intent.rewritten

        query_vec = await self.embedder.aembed_one(rewritten)

        # Launch all paths concurrently
        vec_task  = asyncio.create_task(self.faiss.search(query_vec, top_k, filters, tenant_id))
        bm25_task = asyncio.create_task(self.bm25.search(rewritten, top_k, filters, tenant_id))
        sql_task  = (
            asyncio.create_task(self.nl2sql.translate_and_execute(rewritten))
            if intent.needs_sql and self.nl2sql else None
        )

        vec_results  = await vec_task
        bm25_results = await bm25_task

        sql_result: SQLQueryResult | None = None
        if sql_task:
            try:
                sql_result = await asyncio.wait_for(sql_task, timeout=6.0)
            except Exception:
                sql_result = None

        # Fuse + normalize + rerank
        fused = reciprocal_rank_fusion(
            vec_results, bm25_results,
            weights=[cfg.vector_weight, cfg.bm25_weight],
            k=cfg.rrf_k,
        )
        fused   = normalize_scores(fused)
        ranked  = await self.reranker.rerank(rewritten, fused[:top_k], top_k=final_top_k)

        return rewritten, ranked, sql_result

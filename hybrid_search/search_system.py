"""
SearchSystem — top-level facade, tenant-aware.

Every operation accepts a tenant_id. Isolation is enforced at the
Qdrant collection / Quickwit index level (configurable via TENANT_STRATEGY).

Self-hosted services required (see docker-compose.yml):
  • Qdrant  — vector search  (http://localhost:6333)
  • Quickwit — BM25 search   (http://localhost:7280)
  • Ollama  — LLM generation (http://localhost:11434)  [or Anthropic/OpenAI]

Usage
-----
system = SearchSystem()
await system.startup()                          # ensure collections/indexes exist

# Ingest
result = await system.ingest_documents(Path("docs/"), tenant_id="acme")
result = await system.sync_db_table("products", tenant_id="acme")

# Search without generation
rewritten, results, sql = await system.search("laptops under $1000", tenant_id="acme")

# Chat with history
response = await system.chat("What laptops are under $1000?", tenant_id="acme")
response = await system.chat("Which has the best battery?", tenant_id="acme")  # follow-up

# Stream
async for chunk in await system.chat("Summarise the products", tenant_id="acme", stream=True):
    print(chunk, end="", flush=True)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import AsyncIterator

from .core.models import ChatMessage, ChatResponse, SearchResult, SQLQueryResult, get_config
from .core.embedder import get_embedder
from .indexes.faiss_index import FaissIndex
from .indexes.bm25_index import BM25Index
from .ingestion.doc_pipeline import DocumentPipeline, IngestResult
from .ingestion.schema_registry import SchemaRegistry
from .ingestion.cdc_worker import CDCWorker
from .retrieval.engine import SearchEngine
from .retrieval.nl2sql import NLToSQLTranslator
from .generation.llm_client import LLMClient


class SearchSystem:
    def __init__(self, registry_path: str = ".index_registry.json") -> None:
        cfg = get_config()

        # ── Indexes (self-hosted, no API key) ─────────────────────────────────
        self.faiss   = FaissIndex()
        self.bm25 = BM25Index()

        # ── Embedder (local sentence-transformers) ────────────────────────────
        self.embedder = get_embedder()

        # ── Schema registry + NL-to-SQL ───────────────────────────────────────
        self.schema   = SchemaRegistry()
        self.nl2sql   = NLToSQLTranslator(self.schema)

        # ── Search engine (vector + BM25 + SQL in parallel) ───────────────────
        self.engine   = SearchEngine(self.faiss, self.bm25, self.embedder, self.nl2sql)

        # ── Ingestion ─────────────────────────────────────────────────────────
        self.pipeline = DocumentPipeline(self.faiss, self.bm25, registry_path)

        # ── LLM (Ollama by default — no API key needed) ───────────────────────
        self.llm = LLMClient()

        # ── Per-tenant chat history ───────────────────────────────────────────
        self._history: dict[str, list[ChatMessage]] = {}
        self._max_history = cfg.max_chat_history

    # ── Startup ───────────────────────────────────────────────────────────────

    async def startup(self, tenant_ids: list[str] | None = None) -> None:
        """
        Ensure Qdrant collections and Quickwit indexes exist.
        Call once at application startup. Safe to call on every restart.
        """
        for tid in (tenant_ids or ["default"]):
            await self.faiss.ensure_collection(tenant_id=tid)
            await self.bm25.ensure_index(tenant_id=tid)

        # Load schema if SQLite path exists
        cfg = get_config()
        if cfg.db_dialect == "sqlite" and Path(cfg.sqlite_path).exists():
            await self.schema.load_sqlite(cfg.sqlite_path)
        elif cfg.db_dialect == "postgres" and cfg.db_url:
            await self.schema.load_postgres(cfg.db_url)

    # ── Tenant management ─────────────────────────────────────────────────────

    async def create_tenant(self, tenant_id: str) -> None:
        """Provision indexes for a new tenant."""
        await self.faiss.ensure_collection(tenant_id=tenant_id)
        await self.bm25.ensure_index(tenant_id=tenant_id)

    async def delete_tenant(self, tenant_id: str) -> None:
        """Remove all data for a tenant (collection strategy only)."""
        await self.faiss.delete_tenant(tenant_id)
        await self.bm25.delete_index(tenant_id)
        self._history.pop(tenant_id, None)

    # ── Ingestion ─────────────────────────────────────────────────────────────

    async def ingest_documents(
        self,
        docs_dir: Path,
        tenant_id: str = "default",
        incremental: bool = True,
    ) -> IngestResult:
        """Ingest/update documents. Skips unchanged files when incremental=True."""
        return await self.pipeline.ingest_directory(docs_dir, tenant_id, incremental)

    async def ingest_texts(
        self,
        texts: list[str],
        source_id: str = "inline",
        tenant_id: str = "default",
    ) -> IngestResult:
        """Ingest raw text strings (API payloads, notes, etc.)."""
        return await self.pipeline.ingest_texts(texts, source_id, tenant_id)

    async def sync_db_table(
        self,
        table: str,
        tenant_id: str = "default",
        db_path: str | None = None,
    ) -> int:
        """
        Backfill a DB table into the search indexes (initial sync or full refresh).
        For incremental sync use the CDCWorker with Redpanda/Kafka.
        """
        cfg = get_config()
        db_path = db_path or cfg.sqlite_path
        worker = CDCWorker(
            faiss=self.faiss,
            bm25=self.bm25,
            tenant_id=tenant_id,
        )
        return await worker.sync_table_sqlite(db_path, table)

    async def watch_documents(
        self,
        docs_dir: Path,
        tenant_id: str = "default",
        interval: float = 30.0,
    ) -> None:
        """Poll for file changes and re-index incrementally. Runs until cancelled."""
        await self.pipeline.watch(docs_dir, tenant_id, interval)

    # ── Search (retrieval only, no generation) ────────────────────────────────

    async def search(
        self,
        query: str,
        tenant_id: str = "default",
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> tuple[str, list[SearchResult], SQLQueryResult | None]:
        """
        Run hybrid search without LLM generation.
        Returns (rewritten_query, ranked_results, sql_result).
        """
        history_dicts = [{"role": m.role, "content": m.content}
                         for m in self._history.get(tenant_id, [])]
        return await self.engine.search(
            query,
            tenant_id=tenant_id,
            chat_history=history_dicts,
            top_k=top_k,
            filters=filters,
        )

    # ── Chat (retrieval + generation) ─────────────────────────────────────────

    async def chat(
        self,
        query: str,
        tenant_id: str = "default",
        stream: bool = False,
    ) -> "ChatResponse | AsyncIterator[str]":
        """
        Full RAG pipeline: search → generate → update history.
        Each tenant has its own isolated chat history.
        """
        history_dicts = [{"role": m.role, "content": m.content}
                         for m in self._history.get(tenant_id, [])]
        rewritten, results, sql_result = await self.engine.search(
            query, tenant_id=tenant_id, chat_history=history_dicts
        )

        history_msgs = self._history.get(tenant_id, [])

        if stream:
            return self.llm.generate_stream(rewritten, results, sql_result, history_msgs)

        response = await self.llm.generate(rewritten, results, sql_result, history_msgs)
        response.query_rewritten = rewritten

        self._push(tenant_id, ChatMessage("user",      query))
        self._push(tenant_id, ChatMessage("assistant", response.answer))
        return response

    async def record_turn(self, query: str, answer: str, tenant_id: str = "default") -> None:
        """Manually record a streaming turn after it completes."""
        self._push(tenant_id, ChatMessage("user",      query))
        self._push(tenant_id, ChatMessage("assistant", answer))

    def reset_history(self, tenant_id: str = "default") -> None:
        self._history.pop(tenant_id, None)

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def stats(self, tenant_id: str = "default") -> dict:
        qdrant_count   = await self.faiss.count(tenant_id)
        quickwit_count = await self.bm25.count(tenant_id)
        return {
            "tenant_id":      tenant_id,
            "vector_chunks":  qdrant_count,
            "bm25_chunks":    quickwit_count,
            "schema_tables":  len(self.schema.table_names),
            "history_turns":  len(self._history.get(tenant_id, [])) // 2,
            "llm_backend":    get_config().llm_backend,
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _push(self, tenant_id: str, msg: ChatMessage) -> None:
        hist = self._history.setdefault(tenant_id, [])
        hist.append(msg)
        max_msgs = self._max_history * 2
        if len(hist) > max_msgs:
            self._history[tenant_id] = hist[-max_msgs:]

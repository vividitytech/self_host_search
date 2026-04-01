"""Core configuration and shared data models."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # ── LLM backend ─────────────────────────────────────────────────────────
    llm_backend: str      = field(default_factory=lambda: os.getenv("LLM_BACKEND", "ollama"))
    ollama_base_url: str  = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str     = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1"))
    anthropic_api_key: str= field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_model: str  = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"))
    openai_api_key: str   = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str     = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    # ── Embeddings (local sentence-transformers, no key needed) ──────────────
    embed_model: str      = field(default_factory=lambda: os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
    embed_dim: int        = int(os.getenv("EMBED_DIM", "384"))
    embed_batch_size: int = int(os.getenv("EMBED_BATCH_SIZE", "64"))

    # ── Faiss in-process vector index (NO server, NO HTTP) ───────────────────
    faiss_store_dir: str   = field(default_factory=lambda: os.getenv("FAISS_STORE_DIR", ".faiss_store"))
    faiss_index_type: str  = field(default_factory=lambda: os.getenv("FAISS_INDEX_TYPE", "flat"))
    # flat   = exact cosine, any size up to RAM (default)
    # ivf    = approximate, 10x faster at 1M+ vectors, needs training
    # ivfpq  = approximate + quantised, 50x less RAM, good for 10M+

    # ── BM25s in-process full-text index (NO server, NO HTTP) ────────────────
    bm25_store_dir: str = field(default_factory=lambda: os.getenv("BM25_STORE_DIR", ".bm25_store"))

    # ── SQL database (queried directly via NL-to-SQL, no row duplication) ────
    sqlite_path: str  = field(default_factory=lambda: os.getenv("SQLITE_PATH", "data/sample_db/main.db"))
    db_url: str       = field(default_factory=lambda: os.getenv("DB_URL", ""))
    db_dialect: str   = field(default_factory=lambda: os.getenv("DB_DIALECT", "sqlite"))
    db_pool_size: int = int(os.getenv("DB_POOL_SIZE", "10"))

    # ── Kafka/Redpanda CDC (optional — for real-time DB sync) ────────────────
    kafka_bootstrap: str    = field(default_factory=lambda: os.getenv("KAFKA_BOOTSTRAP", "localhost:9092"))
    kafka_topic_prefix: str = field(default_factory=lambda: os.getenv("KAFKA_TOPIC_PREFIX", "dbserver1.public"))

    # ── Search tuning ─────────────────────────────────────────────────────────
    top_k: int            = int(os.getenv("TOP_K", "20"))
    final_top_k: int      = int(os.getenv("FINAL_TOP_K", "5"))
    rrf_k: float          = float(os.getenv("RRF_K", "60"))
    vector_weight: float  = float(os.getenv("VECTOR_WEIGHT", "0.6"))
    bm25_weight: float    = float(os.getenv("BM25_WEIGHT", "0.4"))
    max_chat_history: int = int(os.getenv("MAX_CHAT_HISTORY", "10"))

    # ── Multi-tenancy ─────────────────────────────────────────────────────────
    # "namespace" — separate Faiss shard + BM25s shard per tenant (default)
    # "filter"    — shared shards, post-filter by tenant_id
    tenant_strategy: str = field(default_factory=lambda: os.getenv("TENANT_STRATEGY", "namespace"))


_cfg: Config | None = None

def get_config() -> Config:
    global _cfg
    if _cfg is None:
        _cfg = Config()
    return _cfg

def reset_config() -> None:
    global _cfg
    _cfg = None


class SourceType(str, Enum):
    DOCUMENT = "document"
    SQL_ROW  = "sql_row"
    API      = "api"


@dataclass
class Chunk:
    id: str
    text: str
    source_type: SourceType
    source_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    tenant_id: str = "default"


@dataclass
class SearchResult:
    chunk: Chunk
    vector_score: float = 0.0
    bm25_score: float   = 0.0
    rrf_score: float    = 0.0
    rerank_score: float = 0.0

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score else self.rrf_score


@dataclass
class SQLQueryResult:
    sql: str
    rows: list[dict[str, Any]]
    explanation: str
    table_names: list[str] = field(default_factory=list)


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class ChatResponse:
    answer: str
    sources: list[dict[str, Any]]
    sql_result: SQLQueryResult | None
    query_rewritten: str
    results: list[SearchResult] = field(default_factory=list)

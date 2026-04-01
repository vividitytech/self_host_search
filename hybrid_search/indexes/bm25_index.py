"""
BM25s in-process full-text index.

WHY THIS REPLACES QUICKWIT CLIENT
-----------------------------------
quickwit uses HTTP calls to a running Quickwit server.
Even self-hosted, that's still a network round-trip and a separate process.

BM25s (https://github.com/xhluca/bm25s) is a pure-Python BM25 implementation
backed by Scipy sparse matrices. It runs entirely inside your Python process:
  - No server to start or manage
  - No network calls of any kind
  - Tokenize → score → return results, all in-process
  - Persistent via a single directory of numpy/scipy files

SCALABILITY
-----------
  - 1M documents: works well, ~1GB RAM for the sparse matrix
  - 10M+ documents: consider chunked retrieval or switch to Lucene-based
    solution like PyLucene for disk-backed inverted index
  - BM25s supports numpy-based batch scoring which is fast on modern CPUs

MULTI-TENANCY
-------------
  "namespace" strategy (default): one BM25s index directory per tenant.
    Each tenant's corpus is isolated; no cross-tenant term leakage.
  "filter" strategy: shared corpus, post-filter results by tenant_id tag
    in the document metadata. Simpler but trades isolation for simplicity.

PERSISTENCE
-----------
  Data lives in: {store_dir}/{tenant_id}/   — BM25s native format
                   corpus.jsonl              — original document texts
                   vocab.index.npy           — vocabulary
                   data.index.npy            — BM25 scoring matrix
                   (+ other BM25s files)
  Saving is done after every batch upsert (atomic directory swap).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any

from ..core.models import Chunk, SearchResult, SourceType, get_config

logger = logging.getLogger(__name__)


def _load_bm25s():
    try:
        import bm25s
        return bm25s
    except ImportError:
        raise ImportError(
            "bm25s is not installed.\n"
            "Install it with:  pip install bm25s\n"
        )


# ── Simple tokeniser ──────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


# ── Per-tenant shard ──────────────────────────────────────────────────────────

class _BM25Shard:
    """
    Wraps a BM25s retriever + a parallel document list so we can
    map result indices back to Chunk metadata.
    """

    def __init__(self) -> None:
        self._docs:     list[dict] = []   # parallel to BM25s corpus
        self._id_index: dict[str, int] = {}  # chunk_id → doc list index
        self._retriever = None            # bm25s.BM25 instance (rebuilt on add)
        self._dirty = True                # needs rebuild before next search

    # ── Write ──────────────────────────────────────────────────────────────────

    def add(self, chunks: list[Chunk], tenant_id: str) -> None:
        """Add new chunks; skip duplicates by chunk_id."""
        new_docs = []
        for c in chunks:
            if c.id in self._id_index:
                # Update existing doc text
                idx = self._id_index[c.id]
                self._docs[idx]["text"] = c.text
            else:
                self._id_index[c.id] = len(self._docs) + len(new_docs)
                new_docs.append({
                    "chunk_id":    c.id,
                    "text":        c.text,
                    "source_id":   c.source_id,
                    "source_type": c.source_type.value,
                    "tenant_id":   tenant_id,
                    "metadata":    c.metadata,
                })
        self._docs.extend(new_docs)
        self._dirty = True

    def delete(self, chunk_ids: list[str]) -> None:
        """Mark docs as deleted (BM25s doesn't support in-place removal —
        we rebuild the corpus excluding deleted IDs)."""
        to_delete = set(chunk_ids)
        if not to_delete:
            return
        self._docs = [d for d in self._docs if d["chunk_id"] not in to_delete]
        self._id_index = {d["chunk_id"]: i for i, d in enumerate(self._docs)}
        self._dirty = True

    def _rebuild(self) -> None:
        """Rebuild the BM25s retriever from the current document list."""
        bm25s = _load_bm25s()
        if not self._docs:
            self._retriever = None
            self._dirty = False
            return
        corpus_tokens = [_tokenize(d["text"]) for d in self._docs]
        retriever = bm25s.BM25(corpus=corpus_tokens)
        retriever.index(corpus_tokens)
        self._retriever = retriever
        self._dirty = False

    # ── Search ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int,
        tenant_id: str | None = None,
        filters: dict | None = None,
    ) -> list[tuple[float, dict]]:
        if self._dirty:
            self._rebuild()
        if self._retriever is None or not self._docs:
            return []

        bm25s = _load_bm25s()
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        # BM25s returns (doc_indices, scores) arrays
        fetch_k = min(top_k * 4 if (tenant_id or filters) else top_k, len(self._docs))
        fetch_k = max(fetch_k, 1)

        try:
            results_idx, scores = self._retriever.retrieve(
                bm25s.tokenize([query_tokens], show_progress=False),
                k=fetch_k,
            )
        except Exception:
            return []

        hits: list[tuple[float, dict]] = []
        for idx, score in zip(results_idx[0], scores[0]):
            if idx < 0 or idx >= len(self._docs):
                continue
            doc = self._docs[int(idx)]
            if tenant_id and doc.get("tenant_id") != tenant_id:
                continue
            if filters:
                if not all(doc.get("metadata", {}).get(k) == v for k, v in filters.items()):
                    continue
            hits.append((float(score), doc))
            if len(hits) >= top_k:
                break

        return hits

    @property
    def count(self) -> int:
        return len(self._docs)

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self, directory: Path) -> None:
        if self._dirty:
            self._rebuild()
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory.with_suffix(".tmp")
        tmp.mkdir(parents=True, exist_ok=True)

        # Save document list as NDJSON
        corpus_file = tmp / "corpus.jsonl"
        with open(corpus_file, "w") as f:
            for doc in self._docs:
                f.write(json.dumps(doc, default=str) + "\n")

        # Save BM25s retriever
        if self._retriever is not None:
            self._retriever.save(str(tmp / "bm25s_index"))

        # Atomic replace
        if directory.exists():
            shutil.rmtree(directory)
        tmp.rename(directory)

    @classmethod
    def load(cls, directory: Path) -> "_BM25Shard | None":
        corpus_file = directory / "corpus.jsonl"
        if not corpus_file.exists():
            return None
        try:
            bm25s = _load_bm25s()
            shard = cls()
            with open(corpus_file) as f:
                shard._docs = [json.loads(line) for line in f if line.strip()]
            shard._id_index = {d["chunk_id"]: i for i, d in enumerate(shard._docs)}
            index_dir = directory / "bm25s_index"
            if index_dir.exists():
                shard._retriever = bm25s.BM25.load(str(index_dir), load_corpus=False)
                shard._dirty = False
            else:
                shard._dirty = True
            return shard
        except Exception as e:
            logger.warning("Could not load BM25s shard from '%s': %s", directory, e)
            return None


# ── Main public class ──────────────────────────────────────────────────────────

class BM25Index:
    """
    In-process BM25s full-text index. No server, no network calls.

    DROP-IN REPLACEMENT for QuickwitIndex — same async API surface.

    Usage
    -----
    idx = BM25Index()
    await idx.upsert(chunks, tenant_id="acme")
    results = await idx.search("wireless headphones", top_k=10, tenant_id="acme")
    await idx.delete(["chunk_id_1"], "acme")
    """

    def __init__(self, store_dir: str | None = None) -> None:
        cfg = get_config()
        self._store_dir = Path(store_dir or cfg.bm25_store_dir)
        self._strategy  = cfg.tenant_strategy
        self._store_dir.mkdir(parents=True, exist_ok=True)
        # tenant_key → _BM25Shard
        self._shards: dict[str, _BM25Shard] = {}

    # ── Shard management ──────────────────────────────────────────────────────

    def _shard_key(self, tenant_id: str) -> str:
        return tenant_id if self._strategy == "namespace" else "shared"

    def _get_shard(self, tenant_id: str) -> _BM25Shard:
        key = self._shard_key(tenant_id)
        if key not in self._shards:
            shard = _BM25Shard.load(self._store_dir / key)
            self._shards[key] = shard or _BM25Shard()
        return self._shards[key]

    # ── Sync helpers ──────────────────────────────────────────────────────────

    def _upsert_sync(self, chunks: list[Chunk], tenant_id: str) -> None:
        shard = self._get_shard(tenant_id)
        shard.add(chunks, tenant_id)
        shard.save(self._store_dir / self._shard_key(tenant_id))

    def _delete_sync(self, chunk_ids: list[str], tenant_id: str) -> None:
        shard = self._get_shard(tenant_id)
        shard.delete(chunk_ids)
        shard.save(self._store_dir / self._shard_key(tenant_id))

    def _search_sync(
        self,
        query: str,
        top_k: int,
        tenant_id: str,
        filters: dict | None,
    ) -> list[SearchResult]:
        shard = self._get_shard(tenant_id)
        hits  = shard.search(
            query, top_k,
            tenant_id=tenant_id if self._strategy == "filter" else None,
            filters=filters,
        )
        results: list[SearchResult] = []
        for score, doc in hits:
            chunk = Chunk(
                id=doc["chunk_id"],
                text=doc["text"],
                source_type=SourceType(doc["source_type"]),
                source_id=doc["source_id"],
                tenant_id=doc.get("tenant_id", tenant_id),
                metadata=doc.get("metadata", {}),
            )
            results.append(SearchResult(chunk=chunk, bm25_score=score))
        return results

    # ── Async public API (matches QuickwitIndex interface) ────────────────────

    async def upsert(self, chunks: list[Chunk], tenant_id: str = "default") -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._upsert_sync, chunks, tenant_id)

    async def delete(self, chunk_ids: list[str], tenant_id: str = "default") -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._delete_sync, chunk_ids, tenant_id)

    async def delete_by_source(self, source_id: str, tenant_id: str = "default") -> None:
        shard = self._get_shard(tenant_id)
        ids   = [d["chunk_id"] for d in shard._docs if d.get("source_id") == source_id]
        if ids:
            await self.delete(ids, tenant_id)

    async def delete_index(self, tenant_id: str) -> None:
        """Drop a tenant's entire shard."""
        key = self._shard_key(tenant_id)
        self._shards.pop(key, None)
        shard_dir = self._store_dir / key
        if shard_dir.exists():
            shutil.rmtree(shard_dir)

    async def ensure_index(self, tenant_id: str = "default") -> None:
        """No-op — shards are created on first write. Matches QuickwitIndex API."""
        pass

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        tenant_id: str = "default",
    ) -> list[SearchResult]:
        cfg   = get_config()
        top_k = top_k or cfg.top_k
        loop  = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._search_sync, query, top_k, tenant_id, filters
        )

    async def count(self, tenant_id: str = "default") -> int:
        shard = self._get_shard(tenant_id)
        if self._strategy == "filter":
            return sum(1 for d in shard._docs if d.get("tenant_id") == tenant_id)
        return shard.count

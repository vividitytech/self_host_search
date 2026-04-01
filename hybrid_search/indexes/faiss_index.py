"""
Faiss in-process vector index.

WHY THIS REPLACES QDRANT CLIENT
--------------------------------
qdrant-client talks to a Qdrant server over HTTP — that's a network call to
a separate process. Even "self-hosted" Qdrant requires a running server.

Faiss (Facebook AI Similarity Search) is a C++ library with Python bindings.
It runs entirely inside your Python process:
  - No server to start or manage
  - No network calls
  - No Docker dependency
  - Sub-millisecond ANN search in-process
  - Persistent via a single .index file + .meta.pkl sidecar

SCALABILITY
-----------
  - Single machine, CPU: IndexFlatIP handles ~1M vectors comfortably
  - For 10M+ vectors: switch to IndexIVFFlat (approximate, faster)
  - For 100M+ vectors: IndexIVFPQ (quantised, much lower memory)
  - GPU: faiss-gpu package, same API

INDEX TYPES (configurable via FAISS_INDEX_TYPE env var)
-------------------------------------------------------
  flat     — exact cosine search, any size up to RAM limit (default)
  ivf      — approximate, ~10x faster at 1M+ vectors, needs training
  ivfpq    — approximate + quantised, ~50x less RAM, good for 10M+

MULTI-TENANCY
-------------
  "namespace" strategy (default): one Faiss index file per tenant.
    Pros: complete isolation, independent backup/restore per tenant.
    Cons: more files to manage.
  "filter" strategy: shared index, every vector carries a tenant_id tag
    in the metadata store; results are post-filtered by tenant_id.
    Pros: one file.
    Cons: post-filter reduces effective recall at high tenant counts.

PERSISTENCE
-----------
  Data lives in:  {store_dir}/{tenant_id}.index    — Faiss index binary
                  {store_dir}/{tenant_id}.meta.pkl  — id→payload mapping
  Both files are written atomically (write to .tmp, then rename).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..core.models import Chunk, SearchResult, SourceType, get_config

logger = logging.getLogger(__name__)

# ── Faiss import with helpful error message ────────────────────────────────────

def _load_faiss():
    try:
        import faiss
        return faiss
    except ImportError:
        raise ImportError(
            "faiss-cpu is not installed.\n"
            "Install it with:\n"
            "  pip install faiss-cpu          # CPU-only (most cases)\n"
            "  pip install faiss-gpu          # if you have NVIDIA GPU\n"
        )


# ── Metadata store ─────────────────────────────────────────────────────────────

class _MetaStore:
    """
    Maps integer Faiss IDs ↔ chunk metadata.
    Faiss only stores float vectors; all chunk data lives here.
    """

    def __init__(self) -> None:
        # int_id → {chunk_id, text, source_id, source_type, tenant_id, metadata}
        self._by_int:  dict[int, dict] = {}
        # chunk_id (str) → int_id — for dedup + delete
        self._by_str:  dict[str, int]  = {}
        self._next_id: int = 0

    def add(self, chunk: Chunk, tenant_id: str) -> int:
        """Register a chunk and return the integer Faiss ID to use."""
        existing = self._by_str.get(chunk.id)
        if existing is not None:
            # Update payload, reuse same int ID
            self._by_int[existing] = self._payload(chunk, tenant_id)
            return existing
        int_id = self._next_id
        self._next_id += 1
        payload = self._payload(chunk, tenant_id)
        self._by_int[int_id] = payload
        self._by_str[chunk.id] = int_id
        return int_id

    def get(self, int_id: int) -> dict | None:
        return self._by_int.get(int_id)

    def delete(self, chunk_ids: list[str]) -> list[int]:
        """Remove entries and return the int IDs that were removed."""
        removed: list[int] = []
        for cid in chunk_ids:
            int_id = self._by_str.pop(cid, None)
            if int_id is not None:
                self._by_int.pop(int_id, None)
                removed.append(int_id)
        return removed

    def int_ids_for_tenant(self, tenant_id: str) -> set[int]:
        """Return all int IDs belonging to a tenant (for filter strategy)."""
        return {
            iid for iid, p in self._by_int.items()
            if p.get("tenant_id") == tenant_id
        }

    def all_chunk_ids(self) -> set[str]:
        return set(self._by_str.keys())

    def count(self) -> int:
        return len(self._by_int)

    @staticmethod
    def _payload(chunk: Chunk, tenant_id: str) -> dict:
        return {
            "chunk_id":    chunk.id,
            "text":        chunk.text,
            "source_id":   chunk.source_id,
            "source_type": chunk.source_type.value,
            "tenant_id":   tenant_id,
            "metadata":    chunk.metadata,
        }

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "by_int":  self._by_int,
            "by_str":  self._by_str,
            "next_id": self._next_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "_MetaStore":
        s = cls()
        s._by_int  = {int(k): v for k, v in d["by_int"].items()}
        s._by_str  = d["by_str"]
        s._next_id = d["next_id"]
        return s


# ── Per-tenant Faiss shard ─────────────────────────────────────────────────────

class _FaissShard:
    """
    One Faiss index + metadata store for a single tenant (or the shared index
    in filter mode).
    """

    def __init__(self, dim: int, index_type: str = "flat") -> None:
        faiss = _load_faiss()
        self.dim = dim
        if index_type == "ivf":
            quantiser = faiss.IndexFlatIP(dim)
            self._index = faiss.IndexIVFFlat(quantiser, dim, 128, faiss.METRIC_INNER_PRODUCT)
            self._needs_training = True
        elif index_type == "ivfpq":
            quantiser = faiss.IndexFlatIP(dim)
            self._index = faiss.IndexIVFPQ(quantiser, dim, 128, 8, 8)
            self._needs_training = True
        else:
            # flat — exact cosine (inner product on unit-norm vectors)
            self._index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
            self._needs_training = False
        self.meta = _MetaStore()

    def add(self, chunk: Chunk, embedding: list[float], tenant_id: str) -> None:
        int_id = self.meta.add(chunk, tenant_id)
        vec = np.array([embedding], dtype=np.float32)
        faiss = _load_faiss()
        ids  = np.array([int_id], dtype=np.int64)
        if self._needs_training and not self._index.is_trained:
            # Not enough data yet — fall back to flat for this call
            pass
        if hasattr(self._index, "add_with_ids"):
            self._index.add_with_ids(vec, ids)
        else:
            self._index.add(vec)

    def add_batch(self, chunks: list[Chunk], embeddings: list[list[float]], tenant_id: str) -> None:
        if not chunks:
            return
        faiss = _load_faiss()
        int_ids = [self.meta.add(c, tenant_id) for c in chunks]
        vecs = np.array(embeddings, dtype=np.float32)
        ids  = np.array(int_ids,   dtype=np.int64)

        if self._needs_training and not self._index.is_trained:
            if len(vecs) >= 256:
                self._index.train(vecs)
            else:
                # Not enough data to train IVF — promote to flat temporarily
                flat = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
                flat.add_with_ids(vecs, ids)
                self._index = flat
                self._needs_training = False
                return

        if hasattr(self._index, "add_with_ids"):
            self._index.add_with_ids(vecs, ids)
        else:
            self._index.add(vecs)

    def search(
        self,
        query_vec: list[float],
        top_k: int,
        tenant_id: str | None = None,
        filters: dict | None = None,
    ) -> list[tuple[float, dict]]:
        """Return list of (score, payload) sorted by score desc."""
        if self._index.ntotal == 0:
            return []

        faiss = _load_faiss()
        qv = np.array([query_vec], dtype=np.float32)
        # Fetch more candidates when we need to post-filter
        fetch_k = min(top_k * 4, self._index.ntotal) if (tenant_id or filters) else top_k
        fetch_k = max(fetch_k, top_k)

        scores, int_ids = self._index.search(qv, fetch_k)
        results: list[tuple[float, dict]] = []

        for score, iid in zip(scores[0], int_ids[0]):
            if iid < 0:
                continue
            payload = self.meta.get(int(iid))
            if payload is None:
                continue
            # Apply tenant filter
            if tenant_id and payload.get("tenant_id") != tenant_id:
                continue
            # Apply metadata filters
            if filters:
                if not all(payload.get("metadata", {}).get(k) == v for k, v in filters.items()):
                    continue
            results.append((float(score), payload))
            if len(results) >= top_k:
                break

        return results

    def remove_by_int_ids(self, int_ids: list[int]) -> None:
        """Remove vectors from the Faiss index by integer IDs."""
        if not int_ids:
            return
        faiss = _load_faiss()
        if hasattr(self._index, "remove_ids"):
            selector = faiss.IDSelectorBatch(
                len(int_ids),
                faiss.swig_ptr(np.array(int_ids, dtype=np.int64))
            )
            self._index.remove_ids(selector)

    @property
    def ntotal(self) -> int:
        return self._index.ntotal


# ── Main public class ──────────────────────────────────────────────────────────

class FaissIndex:
    """
    In-process Faiss vector index. No server, no network calls.

    DROP-IN REPLACEMENT for QdrantIndex — same async API surface.

    Usage
    -----
    idx = FaissIndex()                          # uses FAISS_STORE_DIR env var
    await idx.upsert(chunks, embeddings, "acme")
    results = await idx.search(query_vec, top_k=10, tenant_id="acme")
    await idx.delete(["chunk_id_1", "chunk_id_2"], "acme")
    await idx.save("acme")                      # explicit flush to disk
    """

    def __init__(
        self,
        store_dir: str | None = None,
        index_type: str | None = None,
    ) -> None:
        cfg = get_config()
        self._store_dir  = Path(store_dir or cfg.faiss_store_dir)
        self._index_type = index_type or cfg.faiss_index_type
        self._strategy   = cfg.tenant_strategy
        self._dim        = cfg.embed_dim
        self._store_dir.mkdir(parents=True, exist_ok=True)

        # tenant_id → _FaissShard
        self._shards: dict[str, _FaissShard] = {}

    # ── Shard management ──────────────────────────────────────────────────────

    def _shard_key(self, tenant_id: str) -> str:
        return tenant_id if self._strategy == "namespace" else "shared"

    def _get_shard(self, tenant_id: str) -> _FaissShard:
        key = self._shard_key(tenant_id)
        if key not in self._shards:
            # Try loading from disk first
            shard = self._load_shard(key)
            if shard is None:
                shard = _FaissShard(self._dim, self._index_type)
            self._shards[key] = shard
        return self._shards[key]

    # ── Write (sync helpers — called from async wrappers via executor) ─────────

    def _upsert_sync(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        tenant_id: str,
    ) -> None:
        shard = self._get_shard(tenant_id)
        shard.add_batch(chunks, embeddings, tenant_id)
        self._save_shard(self._shard_key(tenant_id), shard)

    def _delete_sync(self, chunk_ids: list[str], tenant_id: str) -> None:
        shard = self._get_shard(tenant_id)
        removed_ints = shard.meta.delete(chunk_ids)
        shard.remove_by_int_ids(removed_ints)
        self._save_shard(self._shard_key(tenant_id), shard)

    def _delete_tenant_sync(self, tenant_id: str) -> None:
        key = self._shard_key(tenant_id)
        self._shards.pop(key, None)
        for ext in (".index", ".meta.pkl"):
            p = self._store_dir / f"{key}{ext}"
            if p.exists():
                p.unlink()

    def _search_sync(
        self,
        query_vec: list[float],
        top_k: int,
        tenant_id: str,
        filters: dict | None,
    ) -> list[SearchResult]:
        shard = self._get_shard(tenant_id)
        hits  = shard.search(
            query_vec, top_k,
            tenant_id=tenant_id if self._strategy == "filter" else None,
            filters=filters,
        )
        results: list[SearchResult] = []
        for score, payload in hits:
            chunk = Chunk(
                id=payload["chunk_id"],
                text=payload["text"],
                source_type=SourceType(payload["source_type"]),
                source_id=payload["source_id"],
                tenant_id=payload.get("tenant_id", tenant_id),
                metadata=payload.get("metadata", {}),
            )
            results.append(SearchResult(chunk=chunk, vector_score=score))
        return results

    # ── Async public API (matches QdrantIndex interface) ──────────────────────

    async def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        tenant_id: str = "default",
    ) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._upsert_sync, chunks, embeddings, tenant_id)

    async def delete(self, chunk_ids: list[str], tenant_id: str = "default") -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._delete_sync, chunk_ids, tenant_id)

    async def delete_by_source(self, source_id: str, tenant_id: str = "default") -> None:
        shard = self._get_shard(tenant_id)
        chunk_ids = [
            p["chunk_id"] for p in shard.meta._by_int.values()
            if p.get("source_id") == source_id
        ]
        if chunk_ids:
            await self.delete(chunk_ids, tenant_id)

    async def delete_tenant(self, tenant_id: str) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._delete_tenant_sync, tenant_id)

    async def ensure_collection(self, tenant_id: str = "default", dim: int | None = None) -> None:
        """No-op for Faiss — shards are created on first write. Matches QdrantIndex API."""
        pass

    async def search(
        self,
        query_vec: list[float],
        top_k: int | None = None,
        filters: dict | None = None,
        tenant_id: str = "default",
    ) -> list[SearchResult]:
        cfg = get_config()
        top_k = top_k or cfg.top_k
        loop  = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._search_sync, query_vec, top_k, tenant_id, filters
        )

    async def count(self, tenant_id: str = "default") -> int:
        key = self._shard_key(tenant_id)
        shard = self._shards.get(key)
        if shard is None:
            shard = self._load_shard(key)
        if shard is None:
            return 0
        if self._strategy == "filter":
            return len(shard.meta.int_ids_for_tenant(tenant_id))
        return shard.meta.count()

    async def close(self) -> None:
        # Flush all shards to disk
        for key, shard in self._shards.items():
            self._save_shard(key, shard)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _index_path(self, key: str) -> Path:
        return self._store_dir / f"{key}.index"

    def _meta_path(self, key: str) -> Path:
        return self._store_dir / f"{key}.meta.pkl"

    def _save_shard(self, key: str, shard: _FaissShard) -> None:
        faiss = _load_faiss()
        idx_path  = self._index_path(key)
        meta_path = self._meta_path(key)
        # Atomic write: write to .tmp then rename
        tmp_idx  = idx_path.with_suffix(".index.tmp")
        tmp_meta = meta_path.with_suffix(".meta.tmp")
        faiss.write_index(shard._index, str(tmp_idx))
        with open(tmp_meta, "wb") as f:
            pickle.dump({
                "meta":       shard.meta.to_dict(),
                "index_type": self._index_type,
                "dim":        self._dim,
            }, f)
        tmp_idx.replace(idx_path)
        tmp_meta.replace(meta_path)

    def _load_shard(self, key: str) -> _FaissShard | None:
        idx_path  = self._index_path(key)
        meta_path = self._meta_path(key)
        if not idx_path.exists() or not meta_path.exists():
            return None
        try:
            faiss = _load_faiss()
            with open(meta_path, "rb") as f:
                saved = pickle.load(f)
            shard = _FaissShard(saved["dim"], saved.get("index_type", "flat"))
            shard._index = faiss.read_index(str(idx_path))
            shard.meta   = _MetaStore.from_dict(saved["meta"])
            return shard
        except Exception as e:
            logger.warning("Could not load Faiss shard '%s': %s — starting fresh", key, e)
            return None

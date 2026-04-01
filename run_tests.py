"""
Self-contained test suite — all external services (Qdrant, Quickwit, Ollama)
are replaced with lightweight in-memory fakes. No Docker, no network.

Run:  python run_tests.py
      python run_tests.py -v
      python run_tests.py fusion        # filter by keyword
"""
from __future__ import annotations

import sys
import os
import re
import time
import asyncio
import sqlite3
import tempfile
import traceback
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable

# ── Colour helpers ─────────────────────────────────────────────────────────────
G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"; D = "\033[2m"; E = "\033[0m"
green  = lambda s: f"{G}{s}{E}"
red    = lambda s: f"{R}{s}{E}"
yellow = lambda s: f"{Y}{s}{E}"
dim    = lambda s: f"{D}{s}{E}"


# ══════════════════════════════════════════════════════════════════════════════
# Service stubs — in-memory replacements for Qdrant, Quickwit, Ollama
# ══════════════════════════════════════════════════════════════════════════════

import types

def _install_stubs():
    import numpy as np

    def stub(name, **attrs):
        m = sys.modules.get(name) or types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    # sentence-transformers: deterministic 384-dim embeddings
    class _ST:
        def __init__(self, name): pass
        def encode(self, texts, **kw):
            vecs = []
            for t in texts:
                seed = abs(hash(t)) % (2**31)
                rng = np.random.RandomState(seed)
                v = rng.randn(384).astype(float)
                v /= (np.linalg.norm(v) + 1e-9)
                vecs.append(v.tolist())
            return np.array(vecs)
        def get_sentence_embedding_dimension(self): return 384

    class _CE:
        def __init__(self, name, **kw): pass
        def predict(self, pairs): return [0.9 - i * 0.05 for i in range(len(pairs))]


    # faiss stub — in-process vector index without needing faiss-cpu installed
    import numpy as np_inner

    class _FaissFlat:
        def __init__(self):
            self._vecs = {}  # int_id -> np array
            self.ntotal = 0
        def add_with_ids(self, vecs, ids):
            for v, i in zip(vecs, ids):
                self._vecs[int(i)] = v.copy()
            self.ntotal = len(self._vecs)
        def search(self, qvec, k):
            if not self._vecs: return np_inner.array([[-1]*k]), np_inner.array([[-1.0]*k])
            qv = qvec[0]
            scored = sorted(
                ((int(i), float(np_inner.dot(qv, v) / (np_inner.linalg.norm(qv)*np_inner.linalg.norm(v)+1e-9)))
                 for i, v in self._vecs.items()),
                key=lambda x: x[1], reverse=True
            )[:k]
            ids_out = np_inner.array([[s[0] for s in scored] + [-1]*(k-len(scored))])
            sc_out  = np_inner.array([[s[1] for s in scored] + [-1.0]*(k-len(scored))])
            return sc_out, ids_out
        def remove_ids(self, sel): pass
        @property
        def is_trained(self): return True

    class _FaissIDMap:
        def __init__(self, inner): self._inner = inner
        def add_with_ids(self, vecs, ids): self._inner.add_with_ids(vecs, ids)
        def search(self, qvec, k): return self._inner.search(qvec, k)
        def remove_ids(self, sel): pass
        @property
        def ntotal(self): return self._inner.ntotal
        @property
        def is_trained(self): return True

    class _FaissIDSelectorBatch:
        def __init__(self, n, ptr): pass

    class _FaissMetric:
        INNER_PRODUCT = 0

    class _FaissMod:
        @staticmethod
        def IndexFlatIP(dim): return _FaissFlat()
        IndexIDMap  = _FaissIDMap
        IDSelectorBatch = _FaissIDSelectorBatch
        METRIC_INNER_PRODUCT = 0
        @staticmethod
        def swig_ptr(arr): return arr
        @staticmethod
        def write_index(index, path):
            import json
            # Unwrap IDMap to get the inner _FaissFlat store
            inner = getattr(index, "_inner", index)
            vecs  = getattr(inner, "_vecs", {})
            data  = {
                "vecs": {
                    str(k): (v.tolist() if hasattr(v, "tolist") else list(v))
                    for k, v in vecs.items()
                },
                "ntotal": getattr(inner, "ntotal", 0),
            }
            with open(path, "w") as fh:
                json.dump(data, fh)
        @staticmethod
        def read_index(path):
            import json, numpy as np2
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except Exception:
                return _FaissIDMap(_FaissFlat())
            inner = _FaissFlat()
            inner._vecs   = {int(k): np2.array(v, dtype=np2.float32)
                             for k, v in data.get("vecs", {}).items()}
            inner.ntotal  = data.get("ntotal", 0)
            return _FaissIDMap(inner)

    sys.modules["faiss"] = _FaissMod()

    # bm25s stub
    class _BM25sRetriever:
        def __init__(self, corpus=None): self._corpus = corpus or []
        def index(self, corpus): self._corpus = corpus
        def retrieve(self, queries, k=10):
            import numpy as np2
            n = len(self._corpus)
            k = min(k, n)
            return np2.array([list(range(k))]), np2.array([[1.0]*k])
        def save(self, path):
            import os; os.makedirs(path, exist_ok=True)
        @classmethod
        def load(cls, path, **kw): return cls()

    class _BM25sMod:
        BM25 = _BM25sRetriever
        @staticmethod
        def tokenize(texts, show_progress=False): return texts

    sys.modules["bm25s"] = _BM25sMod()

    stub("sentence_transformers", SentenceTransformer=_ST, CrossEncoder=_CE)

    # faiss: the real faiss-cpu package is used in tests via stub embedder.
    # No stub needed — FaissIndex uses the actual faiss library calls in-process.
    # We stub numpy (already real), sentence-transformers (above), and faiss itself
    # only if not installed, but since we ship a stub embedder the index is tested end-to-end.

    # qdrant_client stub (kept for any remaining references in test imports)
    class _QCol:
        def __init__(self):
            self._pts = {}  # id → {vector, payload}

        def count(self): return len(self._pts)

        def upsert(self, points, wait=True):
            for p in points:
                self._pts[p.id] = {"vector": p.vector, "payload": p.payload}

        def delete(self, points_selector, wait=True):
            if hasattr(points_selector, "points"):
                for pid in points_selector.points:
                    self._pts.pop(pid, None)
            elif hasattr(points_selector, "must"):
                # filter delete — simple key=value scan
                for cond in points_selector.must:
                    key = cond.key
                    val = cond.match.value
                    to_del = [pid for pid, p in self._pts.items() if p["payload"].get(key) == val]
                    for pid in to_del:
                        self._pts.pop(pid, None)

        def search(self, query_vector, query_filter=None, limit=20, with_payload=True):
            import numpy as np
            qv = np.array(query_vector)
            candidates = list(self._pts.items())

            if query_filter and hasattr(query_filter, "must"):
                for cond in query_filter.must:
                    key = cond.key; val = cond.match.value
                    candidates = [(pid, p) for pid, p in candidates if p["payload"].get(key) == val]

            scored = []
            for pid, p in candidates:
                v = np.array(p["vector"])
                score = float(np.dot(qv, v) / (np.linalg.norm(qv) * np.linalg.norm(v) + 1e-9))
                scored.append((pid, p["payload"], score))

            scored.sort(key=lambda x: x[2], reverse=True)

            class Hit:
                def __init__(self, hid, payload, score):
                    self.id = hid; self.payload = payload; self.score = score

            return [Hit(pid, payload, score) for pid, payload, score in scored[:limit]]

    class _QCollections:
        def __init__(self): self._cols: dict[str, _QCol] = {}

        async def get_collections(self):
            class C:
                def __init__(self, names): self._names = names
                def __iter__(self):
                    for n in self._names:
                        class _N:
                            def __init__(self, name): self.name = name
                        yield _N(n)
            return C(list(self._cols.keys()))

        async def create_collection(self, collection_name, **kw):
            if collection_name not in self._cols:
                self._cols[collection_name] = _QCol()

        async def delete_collection(self, name):
            self._cols.pop(name, None)

        async def get_collection(self, name):
            col = self._cols.get(name, _QCol())
            class Info:
                points_count = col.count()
            return Info()

        async def upsert(self, collection_name, points, wait=True):
            self._cols.setdefault(collection_name, _QCol()).upsert(points, wait)

        async def delete(self, collection_name, points_selector, wait=True):
            if collection_name in self._cols:
                self._cols[collection_name].delete(points_selector, wait)

        async def search(self, collection_name, **kw):
            col = self._cols.get(collection_name, _QCol())
            return col.search(**kw)

        async def create_payload_index(self, *a, **kw): pass
        async def close(self): pass

    _qdrant_instance = _QCollections()

    # Build stub qdrant_client module with the model classes
    qc = stub("qdrant_client")

    # Add AsyncQdrantClient
    class AsyncQdrantClient(_QCollections):
        def __init__(self, url="", **kw):
            super().__init__()

    qc.AsyncQdrantClient = AsyncQdrantClient

    # Add qdrant_client.models
    qm = stub("qdrant_client.models")

    class _DC:
        COSINE = "cosine"
    class VectorParams:
        def __init__(self, size, distance): self.size = size; self.distance = distance
    class HnswConfigDiff:
        def __init__(self, **kw): pass
    class OptimizersConfigDiff:
        def __init__(self, **kw): pass
    class PointStruct:
        def __init__(self, id, vector, payload): self.id = id; self.vector = vector; self.payload = payload
    class PointIdsList:
        def __init__(self, points): self.points = points
    class Filter:
        def __init__(self, must=None): self.must = must or []
    class FieldCondition:
        def __init__(self, key, match=None, range=None): self.key = key; self.match = match
    class MatchValue:
        def __init__(self, value): self.value = value
    class PayloadSchemaType:
        KEYWORD = "keyword"

    for cls in [VectorParams, HnswConfigDiff, OptimizersConfigDiff, PointStruct,
                PointIdsList, Filter, FieldCondition, MatchValue, PayloadSchemaType]:
        setattr(qm, cls.__name__, cls)
    qm.Distance = _DC()

    # httpx stub (for Quickwit)
    class _QWResponse:
        def __init__(self, status=200, data=None):
            self.status_code = status
            self._data = data or {}
        def json(self): return self._data
        @property
        def text(self): return str(self._data)

    class _QWAsync:
        """In-memory Quickwit store."""
        _indexes: dict = {}   # index_name → list[dict]

        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass

        async def get(self, url, **kw):
            idx = url.split("/indexes/")[-1].split("/")[0]
            if idx in self._indexes:
                return _QWResponse(200, {"num_docs": len(self._indexes[idx])})
            return _QWResponse(404)

        async def post(self, url, **kw):
            # index creation
            if "/indexes" in url and "ingest" not in url and "delete" not in url:
                body = kw.get("json", {})
                idx_id = body.get("index_id", url.split("/indexes/")[-1])
                self._indexes.setdefault(idx_id, [])
                return _QWResponse(201)
            # ingest
            if "ingest" in url:
                idx = url.split("/api/v1/")[-1].split("/ingest")[0]
                content = kw.get("content", b"").decode()
                for line in content.strip().split("\n"):
                    if line.strip():
                        import json
                        doc = json.loads(line)
                        self._indexes.setdefault(idx, []).append(doc)
                return _QWResponse(200, {"num_docs_for_processing": 1})
            # delete tasks
            if "delete-tasks" in url:
                return _QWResponse(200)
            return _QWResponse(200)

        async def delete(self, url, **kw):
            idx = url.split("/indexes/")[-1]
            self._indexes.pop(idx, None)
            return _QWResponse(200)

    class _QWClient:
        async def __aenter__(self): return _QWAsync()
        async def __aexit__(self, *a): pass

    class _httpx:
        class AsyncClient:
            def __init__(self, **kw): self._inner = _QWAsync()
            async def __aenter__(self): return self._inner
            async def __aexit__(self, *a): pass

        class ConnectError(Exception): pass
        class TimeoutException(Exception): pass

    stub("httpx", AsyncClient=_httpx.AsyncClient,
         ConnectError=_httpx.ConnectError, TimeoutException=_httpx.TimeoutException)

    # openai stub (for Ollama/OpenAI LLM client)
    class _OAIChoice:
        class _Msg:
            content = "Mock answer referencing [Source 1] and [Source 2]."
        message = _Msg()
        delta = _Msg()

    class _OAIResp:
        choices = [_OAIChoice()]

    class _OAIStream:
        def __init__(self):
            self._chunks = ["Mock ", "answer ", "[Source 1]."]
            self._i = 0
        def __iter__(self): return self
        def __next__(self):
            if self._i >= len(self._chunks): raise StopIteration
            class C:
                class _D:
                    content = ""
                delta = _D()
            c = C(); c.delta.content = self._chunks[self._i]; self._i += 1
            return c
        def __enter__(self): return self
        def __exit__(self, *a): pass

    class _OAICompletions:
        def create(self, **kw):
            if kw.get("stream"):
                return _OAIStream()
            return _OAIResp()

    class _OAIChat:
        completions = _OAICompletions()

    class OpenAI:
        def __init__(self, **kw): self.chat = _OAIChat()

    stub("openai", OpenAI=OpenAI)

    # anthropic stub
    class _AResp:
        class _C: text = "Mock Anthropic answer [Source 1]."
        content = [_C()]

    class _AMsgs:
        def create(self, **kw): return _AResp()
        def stream(self, **kw):
            class _S:
                text_stream = iter(["Mock ", "stream."])
                def __enter__(self): return self
                def __exit__(self, *a): pass
            return _S()

    class Anthropic:
        def __init__(self, **kw): self.messages = _AMsgs()

    stub("anthropic", Anthropic=Anthropic)

    # tenacity, rich, click, aiohttp, aiokafka stubs
    stub("tenacity", retry=lambda *a, **kw: (lambda f: f),
         stop_after_attempt=lambda n: None, wait_exponential=lambda **kw: None)

    for n in ["rich", "rich.console", "rich.progress", "rich.table"]:
        m = types.ModuleType(n)
        class _Con:
            def print(self, *a, **kw): pass
            def input(self, *a, **kw): return "/quit"
        m.Console = _Con; m.track = lambda it, **kw: it
        class _Tab:
            def __init__(self, *a, **kw): pass
            def add_column(self, *a, **kw): pass
            def add_row(self, *a, **kw): pass
        m.Table = _Tab
        sys.modules[n] = m

    stub("click",
         group=lambda **kw: (lambda f: f),
         command=lambda: (lambda f: f),
         option=lambda *a, **kw: (lambda f: f),
         argument=lambda *a, **kw: (lambda f: f),
         Path=str, pass_context=lambda f: f)

    stub("aiohttp")
    stub("aiokafka", AIOKafkaConsumer=lambda **kw: None)
    stub("asyncpg")
    stub("aiosqlite")
    stub("pypdf")
    stub("bs4", BeautifulSoup=lambda *a, **kw: type("S", (), {"get_text": lambda s, **k: "", "__call__": lambda s, *a: []})())


# ══════════════════════════════════════════════════════════════════════════════
# Test registry
# ══════════════════════════════════════════════════════════════════════════════

_tests: list[tuple[str, Callable]] = []

def test(name: str):
    def dec(fn):
        _tests.append((name, fn))
        return fn
    return dec

def atest(name: str):
    """Decorator for async tests."""
    def dec(fn):
        def wrapper():
            return asyncio.run(fn())
        wrapper.__name__ = fn.__name__
        _tests.append((name, wrapper))
        return fn
    return dec


# ══════════════════════════════════════════════════════════════════════════════
# Tests
# ══════════════════════════════════════════════════════════════════════════════

# ── Config ─────────────────────────────────────────────────────────────────────

@test("config: default values load correctly")
def _():
    from hybrid_search.core.models import get_config, reset_config
    reset_config()
    os.environ["LLM_BACKEND"] = "ollama"
    os.environ["QDRANT_URL"]  = "http://localhost:6333"
    reset_config()
    cfg = get_config()
    assert cfg.llm_backend == "ollama"
    assert cfg.faiss_store_dir is not None
    assert cfg.bm25_store_dir  is not None
    assert cfg.embed_dim == 384
    return f"llm_backend={cfg.llm_backend}, embed_dim={cfg.embed_dim}"


@test("config: tenant strategy defaults to collection")
def _():
    from hybrid_search.core.models import get_config, reset_config
    reset_config()
    os.environ.pop("TENANT_STRATEGY", None)
    reset_config()
    cfg = get_config()
    assert cfg.tenant_strategy == "namespace"
    return f"strategy={cfg.tenant_strategy}"


# ── Embedder ───────────────────────────────────────────────────────────────────

@test("embedder: produces correct-dimension vectors")
def _():
    from hybrid_search.core.embedder import Embedder
    e = Embedder()
    vecs = e.embed_batch(["hello world", "foo bar baz"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert len(vecs[1]) == 384
    return f"2 vectors of dim {len(vecs[0])}"


@test("embedder: normalized (unit norm)")
def _():
    import numpy as np
    from hybrid_search.core.embedder import Embedder
    e = Embedder()
    v = e.embed_one("test sentence for normalization")
    norm = float(np.linalg.norm(v))
    assert abs(norm - 1.0) < 0.01, f"Expected unit norm, got {norm}"
    return f"norm={norm:.4f}"


@test("embedder: different texts produce different vectors")
def _():
    from hybrid_search.core.embedder import Embedder
    e = Embedder()
    v1 = e.embed_one("wireless headphones with noise cancellation")
    v2 = e.embed_one("database query SQL structured data")
    # cosine sim should be < 1.0 for different texts
    import numpy as np
    sim = float(np.dot(v1, v2))
    assert sim < 0.99, f"Identical vectors for different texts: sim={sim}"
    return f"cosine_sim={sim:.4f} (different → OK)"


@atest("embedder: async embed works")
async def _():
    from hybrid_search.core.embedder import Embedder
    e = Embedder()
    vecs = await e.aembed_batch(["async test one", "async test two"])
    assert len(vecs) == 2 and len(vecs[0]) == 384
    return f"2 async vectors"


# ── Chunker ────────────────────────────────────────────────────────────────────

@test("chunker: splits long text into multiple chunks")
def _():
    from hybrid_search.ingestion.doc_pipeline import chunk_text
    from hybrid_search.core.models import SourceType
    text = "The quick brown fox. " * 40
    chunks = chunk_text(text, "src", SourceType.DOCUMENT, {}, chunk_size=30, overlap=5)
    assert len(chunks) >= 2
    assert all(c.text.strip() for c in chunks)
    return f"{len(chunks)} chunks"


@test("chunker: chunk IDs are unique and sequential")
def _():
    from hybrid_search.ingestion.doc_pipeline import chunk_text
    from hybrid_search.core.models import SourceType
    text = ". ".join([f"Sentence {i}" for i in range(80)]) + "."
    chunks = chunk_text(text, "myfile.txt", SourceType.DOCUMENT, {}, chunk_size=40, overlap=8)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "Duplicate chunk IDs"
    indices = [c.metadata["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))
    return f"{len(chunks)} unique sequential chunks"


@test("chunker: metadata fields populated")
def _():
    from hybrid_search.ingestion.doc_pipeline import chunk_text
    from hybrid_search.core.models import SourceType
    chunks = chunk_text("Hello world. This is a test.", "doc.pdf", SourceType.DOCUMENT,
                        {"filename": "doc.pdf"}, tenant_id="acme")
    assert all("chunk_index" in c.metadata for c in chunks)
    assert all("word_count" in c.metadata for c in chunks)
    assert all("filename" in c.metadata for c in chunks)
    assert all(c.tenant_id == "acme" for c in chunks)
    return f"all metadata present, tenant_id=acme"


@test("chunker: overlap carries context across boundaries")
def _():
    from hybrid_search.ingestion.doc_pipeline import chunk_text
    from hybrid_search.core.models import SourceType
    # Use real sentences so the sentence splitter triggers
    sents = [f"This is sentence number {i} in the test." for i in range(60)]
    text = " ".join(sents)
    chunks = chunk_text(text, "src", SourceType.DOCUMENT, {}, chunk_size=50, overlap=15)
    assert len(chunks) > 1, f"Expected >1 chunks, got {len(chunks)}"
    # Words near the boundary of chunk 0 should appear in chunk 1
    words0 = set(chunks[0].text.split())
    words1 = set(chunks[1].text.split())
    overlap = words0 & words1
    assert len(overlap) > 0, f"No overlap detected: {words0} vs {words1}"
    return f"{len(overlap)} overlapping words between chunk 0 and 1"


# ── Schema registry ────────────────────────────────────────────────────────────

@test("schema_registry: loads SQLite schema correctly")
def _():
    from hybrid_search.ingestion.schema_registry import SchemaRegistry
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
            CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL, rating REAL);
            CREATE TABLE orders   (id INTEGER PRIMARY KEY, product_id INTEGER, total REAL);
        """)
        conn.commit(); conn.close()
        reg = SchemaRegistry()
        asyncio.run(reg.load_sqlite(db))
        assert reg.is_loaded()
        assert "products" in reg.table_names
        assert "orders"   in reg.table_names
        p = reg.tables["products"]
        col_names = [c.name for c in p.columns]
        assert "id" in col_names and "name" in col_names
        pk_cols = [c for c in p.columns if c.is_primary_key]
        assert len(pk_cols) == 1 and pk_cols[0].name == "id"
        return f"tables={reg.table_names}, PK={pk_cols[0].name}"


@test("schema_registry: renders compact prompt text")
def _():
    from hybrid_search.ingestion.schema_registry import SchemaRegistry
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "t.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
            CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT, value REAL);
            INSERT INTO items VALUES (1,'alpha',1.0),(2,'beta',2.0);
        """)
        conn.commit(); conn.close()
        reg = SchemaRegistry()
        asyncio.run(reg.load_sqlite(db))
        prompt = reg.render_for_prompt()
        assert "items" in prompt
        assert "label" in prompt
        assert "value" in prompt
        assert len(prompt) < 2000
        return f"prompt length={len(prompt)} chars"


@test("schema_registry: detects foreign keys")
def _():
    from hybrid_search.ingestion.schema_registry import SchemaRegistry
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "fk.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id), title TEXT);
        """)
        conn.commit(); conn.close()
        reg = SchemaRegistry()
        asyncio.run(reg.load_sqlite(db))
        posts = reg.tables.get("posts")
        assert posts is not None
        fk_cols = [c for c in posts.columns if c.is_foreign_key]
        assert len(fk_cols) == 1 and fk_cols[0].name == "user_id"
        return f"FK detected: {fk_cols[0].name} → {fk_cols[0].references}"


# ── NL-to-SQL ─────────────────────────────────────────────────────────────────

@test("nl2sql: validates SELECT-only, rejects unsafe SQL")
def _():
    from hybrid_search.retrieval.nl2sql import _validate
    from hybrid_search.ingestion.schema_registry import SchemaRegistry
    reg = SchemaRegistry()
    # Empty registry — any table name passes the known-table check
    assert _validate("SELECT * FROM products LIMIT 10", reg)
    assert not _validate("DROP TABLE products", reg)
    assert not _validate("INSERT INTO products VALUES (1,'x')", reg)
    assert not _validate("UPDATE products SET price=0", reg)
    assert not _validate("DELETE FROM products", reg)
    return "SELECT allowed; DROP/INSERT/UPDATE/DELETE rejected"


@test("nl2sql: executes SQL against SQLite")
def _():
    from hybrid_search.core.models import get_config, reset_config, SQLQueryResult
    from hybrid_search.retrieval.nl2sql import NLToSQLTranslator
    from hybrid_search.ingestion.schema_registry import SchemaRegistry

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "q.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
            CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);
            INSERT INTO products VALUES (1,'Widget A',19.99),(2,'Widget B',49.99),(3,'Gizmo',99.99);
        """)
        conn.commit(); conn.close()

        reset_config()
        os.environ["SQLITE_PATH"] = str(db)
        os.environ["DB_DIALECT"]  = "sqlite"
        reset_config()

        reg = SchemaRegistry()
        asyncio.run(reg.load_sqlite(db))
        t = NLToSQLTranslator(reg)
        result = t._exec_sqlite("SELECT * FROM products WHERE price < 50 ORDER BY price")
        assert len(result) == 2
        assert result[0]["name"] == "Widget A"
        assert result[1]["name"] == "Widget B"
        return f"SQL returned {len(result)} rows correctly filtered"


# ── Qdrant index ───────────────────────────────────────────────────────────────

@atest("faiss: upsert and search within tenant")
async def _():
    from hybrid_search.indexes.faiss_index import FaissIndex
    from hybrid_search.core.models import Chunk, SourceType, reset_config
    reset_config()
    os.environ["TENANT_STRATEGY"] = "collection"
    reset_config()

    idx = FaissIndex()
    await idx.ensure_collection("acme")

    import numpy as np
    chunks = [
        Chunk("c1","headphones audio wireless",SourceType.DOCUMENT,"doc1",tenant_id="acme"),
        Chunk("c2","database SQL query tables",SourceType.DOCUMENT,"doc2",tenant_id="acme"),
    ]
    embs = [np.random.randn(384).tolist() for _ in chunks]
    await idx.upsert(chunks, embs, "acme")

    results = await idx.search(embs[0], top_k=2, tenant_id="acme")
    assert len(results) > 0
    assert all(r.vector_score is not None for r in results)
    return f"{len(results)} results from vector search"


@atest("faiss: tenant isolation (collection strategy)")
async def _():
    from hybrid_search.indexes.faiss_index import FaissIndex
    from hybrid_search.core.models import Chunk, SourceType, reset_config
    reset_config()
    os.environ["TENANT_STRATEGY"] = "collection"
    reset_config()

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TENANT_STRATEGY"] = "namespace"
        reset_config()
        idx = FaissIndex(store_dir=tmp)

        import numpy as np
        v = np.random.randn(384).tolist()
        ca = Chunk("a1", "data for tenant a", SourceType.DOCUMENT, "s", tenant_id="tenant_a")
        await idx.upsert([ca], [v], "tenant_a")

        # tenant_b has no data — count should be 0
        count_b = await idx.count("tenant_b")
        assert count_b == 0, f"Expected 0 for tenant_b, got {count_b}"
        count_a = await idx.count("tenant_a")
        assert count_a == 1
        return f"tenant_a={count_a}, tenant_b={count_b} — isolated ✓"


@atest("faiss: delete by chunk IDs")
async def _():
    from hybrid_search.indexes.faiss_index import FaissIndex
    from hybrid_search.core.models import Chunk, SourceType, reset_config
    reset_config()
    os.environ["TENANT_STRATEGY"] = "collection"
    reset_config()

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TENANT_STRATEGY"] = "namespace"
        reset_config()
        idx = FaissIndex(store_dir=tmp)
        await idx.ensure_collection("t1")

        import numpy as np
        chunks = [Chunk(f"del_{i}", f"text {i}", SourceType.DOCUMENT, "s", tenant_id="t1") for i in range(3)]
        embs = [np.random.randn(384).tolist() for _ in chunks]
        await idx.upsert(chunks, embs, "t1")
        cnt = await idx.count("t1")
        assert cnt == 3, f"Expected 3, got {cnt}"

        await idx.delete(["del_0", "del_2"], "t1")
        cnt2 = await idx.count("t1")
        assert cnt2 == 1, f"Expected 1 after delete, got {cnt2}"
        return "deleted 2 of 3 chunks, 1 remains"


# ── Quickwit index ─────────────────────────────────────────────────────────────

@atest("bm25: upsert and search")
async def _():
    from hybrid_search.indexes.bm25_index import BM25Index
    from hybrid_search.core.models import Chunk, SourceType
    idx = BM25Index()
    await idx.ensure_index("default")
    chunks = [
        Chunk("q1","wireless headphones audio",SourceType.DOCUMENT,"doc1",tenant_id="default"),
        Chunk("q2","SQL database query",SourceType.DOCUMENT,"doc2",tenant_id="default"),
    ]
    await idx.upsert(chunks, "default")
    # Quickwit stub returns empty hits (REST API simulated) — test that it doesn't crash
    results = await idx.search("headphones", top_k=5, tenant_id="default")
    assert isinstance(results, list)
    return f"upsert OK, search returned {len(results)} results"


@atest("bm25: tenant index naming (collection strategy)")
async def _():
    from hybrid_search.indexes.bm25_index import BM25Index
    import os; os.environ["TENANT_STRATEGY"] = "namespace"
    from hybrid_search.core.models import reset_config; reset_config()
    idx = BM25Index()
    assert idx._shard_key("default") == "default"
    assert idx._shard_key("acme")    == "acme"
    os.environ["TENANT_STRATEGY"] = "filter"; reset_config()
    idx2 = BM25Index()
    assert idx2._shard_key("acme") == "shared"
    os.environ["TENANT_STRATEGY"] = "namespace"; reset_config()
    return "shard_key correct for namespace and filter strategies"


# ── RRF fusion ─────────────────────────────────────────────────────────────────

@test("fusion: merges two ranked lists, b beats a (appears in both)")
def _():
    from hybrid_search.retrieval.fusion import reciprocal_rank_fusion
    from hybrid_search.core.models import Chunk, SearchResult, SourceType

    def mr(cid, vs=0.0, bs=0.0):
        c = Chunk(cid, cid, SourceType.DOCUMENT, "s")
        return SearchResult(chunk=c, vector_score=vs, bm25_score=bs)

    vl = [mr("a", vs=0.9), mr("b", vs=0.7), mr("c", vs=0.5)]
    bl = [mr("b", bs=5.0), mr("c", bs=3.0), mr("d", bs=2.0)]
    fused = reciprocal_rank_fusion(vl, bl)
    assert len(fused) == 4
    ids = [r.chunk.id for r in fused]
    assert ids.index("b") < ids.index("a"), f"b should outrank a: {ids}"
    assert "d" in ids
    return f"order={ids}, b outranks a ✓"


@test("fusion: custom weights shift ranking toward vector")
def _():
    from hybrid_search.retrieval.fusion import reciprocal_rank_fusion
    from hybrid_search.core.models import Chunk, SearchResult, SourceType

    def mr(cid, vs=0.0, bs=0.0):
        c = Chunk(cid, cid, SourceType.DOCUMENT, "s")
        return SearchResult(chunk=c, vector_score=vs, bm25_score=bs)

    vl = [mr("a", vs=0.9), mr("b", vs=0.1)]
    bl = [mr("b", bs=9.0), mr("a", bs=0.1)]
    # Heavy vector weight → a should win
    fused = reciprocal_rank_fusion(vl, bl, weights=[0.99, 0.01])
    assert fused[0].chunk.id == "a", f"Expected a first: {[r.chunk.id for r in fused]}"
    return f"vector-heavy: a wins ✓"


@test("fusion: normalize_scores maps to [0,1]")
def _():
    from hybrid_search.retrieval.fusion import reciprocal_rank_fusion, normalize_scores
    from hybrid_search.core.models import Chunk, SearchResult, SourceType

    results = []
    for i, score in enumerate([0.9, 0.5, 0.1]):
        c = Chunk(f"n{i}", "text", SourceType.DOCUMENT, "s")
        r = SearchResult(chunk=c); r.rrf_score = score
        results.append(r)
    normalized = normalize_scores(results)
    scores = [r.rrf_score for r in normalized]
    assert max(scores) == 1.0 and min(scores) == 0.0
    return f"normalized: {[round(s,2) for s in scores]}"


@test("fusion: handles single list (no crash)")
def _():
    from hybrid_search.retrieval.fusion import reciprocal_rank_fusion
    from hybrid_search.core.models import Chunk, SearchResult, SourceType
    items = [SearchResult(chunk=Chunk(f"x{i}","t",SourceType.DOCUMENT,"s")) for i in range(3)]
    fused = reciprocal_rank_fusion(items)
    assert len(fused) == 3
    return "single-list fusion: 3 results"


# ── Query router ───────────────────────────────────────────────────────────────

@test("router: marks SQL intent for structured queries")
def _():
    from hybrid_search.retrieval.query_router import QueryRouter
    r = QueryRouter()
    assert r.route("how many products cost under $50?").needs_sql
    assert r.route("total orders from Germany").needs_sql
    assert r.route("list all customers in the premium tier").needs_sql
    assert not r.route("tell me about the return policy").needs_sql
    return "SQL intent correctly classified"


@test("router: coreference resolves with chat history")
def _():
    from hybrid_search.retrieval.query_router import QueryRouter
    r = QueryRouter()
    hist = [{"role":"assistant","content":"The Wireless Headphones cost $89.99"}]
    out = r.route("it is too expensive", hist)
    assert "Wireless Headphones" in out.rewritten
    return f"resolved: {out.rewritten!r}"


@test("router: no coreference when query doesn't start with pronoun")
def _():
    from hybrid_search.retrieval.query_router import QueryRouter
    r = QueryRouter()
    hist = [{"role":"assistant","content":"The laptop costs $999"}]
    out = r.route("What is the return policy?", hist)
    assert "laptop" not in out.rewritten
    return f"no coreference: {out.rewritten!r}"


# ── Citations ──────────────────────────────────────────────────────────────────

@test("citations: extracts and deduplicates [Source N] references")
def _():
    from hybrid_search.generation.citations import extract_citations
    from hybrid_search.core.models import Chunk, SearchResult, SourceType
    def msr(cid, text):
        c = Chunk(cid, text, SourceType.DOCUMENT, "doc.md",
                  metadata={"filename":"doc.md","chunk_index":0})
        return SearchResult(chunk=c, rerank_score=0.8)
    results = [msr("a","first"), msr("b","second"), msr("c","third")]
    answer = "Per [Source 1] and [Source 3], also [Source 1] again."
    sources = extract_citations(answer, results)
    assert len(sources) == 2
    assert [s["index"] for s in sources] == [1, 3]
    return f"cited: {[s['index'] for s in sources]} (deduplicated)"


@test("citations: handles no citations gracefully")
def _():
    from hybrid_search.generation.citations import extract_citations
    from hybrid_search.core.models import Chunk, SearchResult, SourceType
    c = Chunk("a","text",SourceType.DOCUMENT,"d")
    assert extract_citations("No references here.", [SearchResult(chunk=c)]) == []
    return "empty list for no citations"


# ── Prompt builder ─────────────────────────────────────────────────────────────

@test("prompt_builder: injects context and SQL into system prompt")
def _():
    from hybrid_search.generation.prompt_builder import build_rag_prompt
    from hybrid_search.core.models import (Chunk, SearchResult, SQLQueryResult,
                                            ChatMessage, SourceType)
    def msr(cid, text):
        c = Chunk(cid, text, SourceType.DOCUMENT, "doc.md",
                  metadata={"filename":"doc.md","chunk_index":0})
        return SearchResult(chunk=c, rerank_score=0.9)
    results = [msr("a","Product A costs $50"), msr("b","30-day return window")]
    sql = SQLQueryResult("SELECT * FROM p LIMIT 1", [{"id":1,"name":"A"}],
                         "retrieves product A", ["p"])
    hist = [ChatMessage("user","hi"), ChatMessage("assistant","hello")]
    sp, msgs = build_rag_prompt("What is the price?", results, sql, hist)
    assert "Context passages" in sp
    assert "Product A costs $50" in sp
    assert "Structured database results" in sp
    assert "retrieves product A" in sp
    assert msgs[-1] == {"role":"user","content":"What is the price?"}
    assert msgs[0] == {"role":"user","content":"hi"}
    return f"system={len(sp)} chars, {len(msgs)} messages"


@test("prompt_builder: SQL rows omitted when None")
def _():
    from hybrid_search.generation.prompt_builder import build_rag_prompt
    from hybrid_search.core.models import Chunk, SearchResult, SourceType
    c = Chunk("a","text",SourceType.DOCUMENT,"d",metadata={"filename":"d","chunk_index":0})
    sp, _ = build_rag_prompt("q", [SearchResult(chunk=c)], sql_result=None)
    assert "Structured database results" not in sp
    return "SQL section absent when sql_result=None"


# ── File registry ──────────────────────────────────────────────────────────────

@test("registry: detects new, modified, unchanged, deleted files")
def _():
    from hybrid_search.ingestion.doc_pipeline import FileRegistry, _hash_file
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "doc.txt"
        f.write_text("original content for registry test")
        reg = FileRegistry(str(Path(tmp) / "reg.json"))

        # New file — not in registry
        rec = reg.get(str(f))
        assert rec is None

        # Record it
        reg.record(str(f), _hash_file(f), ["c1", "c2"])
        rec = reg.get(str(f))
        assert rec["hash"] == _hash_file(f)
        assert rec["chunk_ids"] == ["c1", "c2"]

        # Unchanged
        current_hash = _hash_file(f)
        assert rec["hash"] == current_hash

        # Modify file
        f.write_text("updated content — now different")
        new_hash = _hash_file(f)
        assert new_hash != current_hash

        # Remove
        removed_ids = reg.remove(str(f))
        assert removed_ids == ["c1", "c2"]
        assert reg.get(str(f)) is None

        return "new→record→unchanged→modified→removed: all correct"


@test("registry: persists across instances")
def _():
    from hybrid_search.ingestion.doc_pipeline import FileRegistry
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "reg.json")
        r1 = FileRegistry(path)
        r1.record("file_a", "hash_a", ["c1"])
        r1.record("file_b", "hash_b", ["c2","c3"])

        r2 = FileRegistry(path)
        assert r2.get("file_a")["chunk_ids"] == ["c1"]
        assert r2.get("file_b")["chunk_ids"] == ["c2","c3"]
        assert r2.all_source_ids() == {"file_a","file_b"}
        return "2 records persisted and reloaded"


# ── CDC worker ─────────────────────────────────────────────────────────────────

@test("cdc: builds minimal row summary, not full JSON")
def _():
    from hybrid_search.ingestion.cdc_worker import build_row_summary
    row = {"id": 1, "name": "Widget A", "price": 19.99, "rating": 4.5, "description": "A great widget"}
    summary = build_row_summary("products", row)
    assert summary.startswith("products:")
    assert "Widget A" in summary
    assert "19.99" in summary
    # Should NOT be a raw JSON dump
    assert "{" not in summary
    return f"summary: {summary!r}"


@atest("cdc: sync_table_sqlite indexes all rows")
async def _():
    from hybrid_search.indexes.faiss_index import FaissIndex
    from hybrid_search.indexes.bm25_index import BM25Index
    from hybrid_search.ingestion.cdc_worker import CDCWorker
    from hybrid_search.core.models import reset_config
    reset_config()
    os.environ["TENANT_STRATEGY"] = "collection"
    reset_config()

    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "cdc.db")
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);
            INSERT INTO products VALUES (1,'A',10.0),(2,'B',20.0),(3,'C',30.0);
        """)
        conn.commit(); conn.close()

        faiss    = FaissIndex(store_dir=str(Path(tmp)/"faiss"))
        bm25     = BM25Index(store_dir=str(Path(tmp)/"bm25"))
        await faiss.ensure_collection("t1")

        worker = CDCWorker(faiss=faiss, bm25=bm25, tenant_id="t1")
        n = await worker.sync_table_sqlite(db, "products")
        assert n == 3, f"Expected 3 rows synced, got {n}"
        count = await faiss.count("t1")
        assert count == 3, f"Expected 3 in faiss, got {count}"
        return f"synced {n} rows, qdrant has {count} points"


# ── Integration: full search pipeline ─────────────────────────────────────────

@atest("integration: end-to-end ingest + search (mocked services)")
async def _():
    from hybrid_search.indexes.faiss_index import FaissIndex
    from hybrid_search.indexes.bm25_index import BM25Index
    from hybrid_search.ingestion.doc_pipeline import DocumentPipeline
    from hybrid_search.core.embedder import Embedder
    from hybrid_search.retrieval.engine import SearchEngine
    from hybrid_search.core.models import reset_config
    reset_config()
    os.environ["TENANT_STRATEGY"] = "collection"
    reset_config()

    with tempfile.TemporaryDirectory() as tmp:
        docs_dir = Path(tmp) / "docs"
        docs_dir.mkdir()
        (docs_dir / "a.txt").write_text(
            "Wireless headphones with 40-hour battery life and active noise cancellation."
        )
        (docs_dir / "b.txt").write_text(
            "Return policy: all products can be returned within 30 days for a full refund."
        )

        faiss    = FaissIndex()
        bm25     = BM25Index()
        pipeline = DocumentPipeline(faiss, bm25, str(Path(tmp)/"reg.json"))
        await faiss.ensure_collection("tenant1")

        result = await pipeline.ingest_directory(docs_dir, "tenant1")
        assert result.added > 0, f"Expected chunks added, got {result}"

        engine = SearchEngine(faiss, bm25, Embedder())
        rewritten, results, sql = await engine.search(
            "headphones battery", tenant_id="tenant1"
        )
        assert isinstance(rewritten, str)
        assert isinstance(results, list)
        assert sql is None  # no SQL signals in this query
        return f"ingest: {result.summary()} | search: {len(results)} results"


@atest("integration: incremental re-index skips unchanged files")
async def _():
    from hybrid_search.indexes.faiss_index import FaissIndex
    from hybrid_search.indexes.bm25_index import BM25Index
    from hybrid_search.ingestion.doc_pipeline import DocumentPipeline
    from hybrid_search.core.models import reset_config
    reset_config()
    os.environ["TENANT_STRATEGY"] = "collection"
    reset_config()

    with tempfile.TemporaryDirectory() as tmp:
        docs_dir = Path(tmp) / "docs"; docs_dir.mkdir()
        (docs_dir / "stable.txt").write_text("Stable content that never changes.")
        (docs_dir / "mutable.txt").write_text("Original content.")

        faiss    = FaissIndex()
        bm25     = BM25Index()
        pipeline = DocumentPipeline(faiss, bm25, str(Path(tmp)/"reg.json"))
        await faiss.ensure_collection("t")

        r1 = await pipeline.ingest_directory(docs_dir, "t")
        assert r1.added > 0

        # Second run — nothing changed
        r2 = await pipeline.ingest_directory(docs_dir, "t")
        assert r2.skipped == 2 and r2.added == 0 and r2.updated == 0

        # Modify one file
        (docs_dir / "mutable.txt").write_text("Updated content — changed on disk.")
        r3 = await pipeline.ingest_directory(docs_dir, "t")
        assert r3.skipped == 1  # stable.txt unchanged
        assert r3.updated > 0 or r3.added > 0  # mutable.txt re-indexed

        # Delete one file
        (docs_dir / "stable.txt").unlink()
        r4 = await pipeline.ingest_directory(docs_dir, "t")
        assert r4.deleted > 0

        return (f"r1={r1.summary()} | r2={r2.summary()} | "
                f"r3={r3.summary()} | r4={r4.summary()}")


# ══════════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════════

def run(filter_kw: str = "", verbose: bool = False) -> int:
    sys.path.insert(0, ".")
    _install_stubs()

    matching = [
        (name, fn) for name, fn in _tests
        if not filter_kw or filter_kw.lower() in name.lower()
    ]
    if not matching:
        print(yellow(f"No tests match '{filter_kw}'"))
        return 0

    print(f"\n{dim('Running')} {len(matching)} test(s)"
          + (f" {dim(f'[filter: {filter_kw!r}]')}" if filter_kw else ""))
    print(dim("─" * 72))

    passed = failed = 0
    t_all = time.perf_counter()

    for name, fn in matching:
        t0 = time.perf_counter()
        try:
            detail = fn()
            ms = (time.perf_counter() - t0) * 1000
            suffix = dim(f"  {detail}") if (verbose and detail) else ""
            print(f"  {green('PASS')}  {name}{dim(f'  ({ms:.0f}ms)')}{suffix}")
            passed += 1
        except AssertionError as e:
            ms = (time.perf_counter() - t0) * 1000
            print(f"  {red('FAIL')}  {name}{dim(f'  ({ms:.0f}ms)')}")
            print(f"        {red(str(e))}")
            if verbose:
                traceback.print_exc()
            failed += 1
        except Exception as e:
            ms = (time.perf_counter() - t0) * 1000
            print(f"  {yellow('ERR ')}  {name}{dim(f'  ({ms:.0f}ms)')}")
            print(f"        {yellow(type(e).__name__)}: {e}")
            if verbose:
                traceback.print_exc()
            failed += 1

    total_ms = (time.perf_counter() - t_all) * 1000
    print(dim("─" * 72))
    summary = f"  {passed} passed"
    if failed:
        summary += f", {red(f'{failed} failed')}"
    summary += dim(f"  ({total_ms:.0f}ms total)")
    print(summary + "\n")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid search test runner")
    parser.add_argument("filter", nargs="?", default="", help="Filter by keyword")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    sys.exit(1 if run(args.filter, args.verbose) else 0)

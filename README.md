# Self-Hosted Hybrid Search

Production-grade RAG search system, which support search from structured data (sql database) and unstructured data(documents). **Zero external API accounts or billing required.**
Everything runs on your own infrastructure.

## What's inside

| Layer | Technology | License | Notes |
|---|---|---|---|
| Vector search | [Qdrant](https://qdrant.tech) self-hosted | Apache 2.0 | ANN at 100M+ vectors, ~5ms p99 |
| Full-text BM25 | [Quickwit](https://quickwit.io) self-hosted | Apache 2.0 | Sub-second at 1B docs |
| LLM generation | [Ollama](https://ollama.ai) (Llama 3, Mistral…) | MIT | Or Anthropic/OpenAI optionally |
| Embeddings | sentence-transformers (local) | Apache 2.0 | Runs on CPU or your GPU |
| DB sync (CDC) | [Redpanda](https://redpanda.com) (Kafka-compatible) | BSL (free self-host) | Optional — for real-time DB sync |
| Primary DB | SQLite (dev) / PostgreSQL (prod) | — | Queried directly via NL→SQL |

## Key design decisions

### No row serialization for SQL data
The toy approach duplicated every DB row into the search index as JSON text,
paying embedding cost per row and doubling storage. This system generates SQL
from the natural language query and runs it directly against your database.
The DB stays the authoritative source; only a lightweight summary string is
embedded for semantic search.

### BM25 via Quickwit, not rank_bm25
`rank_bm25` (Python) loads the entire corpus into RAM and rebuilds from scratch
on every update. Quickwit stores a sharded inverted index on disk, handles
billions of documents, and delivers sub-second BM25 results via a REST API.

### Vector search via self-hosted Qdrant
ChromaDB is single-node and not designed for multi-tenant SaaS. Self-hosted
Qdrant gives you sharded HNSW, payload filtering inside the graph traversal,
replication, and horizontal scaling — at zero licensing cost.

### Multi-tenant isolation
Two strategies (configurable via `TENANT_STRATEGY`):
- **`collection`** (default) — each tenant gets its own Qdrant collection
  and Quickwit index. Zero cross-tenant data leakage at the storage level.
- **`filter`** — shared indexes, every query filtered by `tenant_id` field.
  Simpler to operate; suitable for many small tenants.

## Quick start

### 1. Start services

```bash
cp .env.example .env
docker compose up -d

# Pull an LLM model into Ollama (first run only — ~4GB)
docker exec ollama ollama pull llama3.1
# Lighter alternative:
# docker exec ollama ollama pull mistral
```

### 2. Initialize

```bash
pip install -r requirements.txt
python data/create_sample_db.py     # create sample SQLite database
python -m hybrid_search.cli startup # create Qdrant collections + Quickwit indexes
```

### 3. Index data

```bash
# Index documents (incremental — re-run anytime, only changes are re-indexed)
python -m hybrid_search.cli ingest data/sample_docs/ --tenant default

# Index DB tables (backfill; real-time sync uses Redpanda CDC)
python -m hybrid_search.cli ingest-db products
python -m hybrid_search.cli ingest-db orders

# Watch for file changes and re-index automatically
python -m hybrid_search.cli watch data/sample_docs/ --interval 30
```

### 4. Chat

```bash
# Interactive terminal chat
python -m hybrid_search.cli chat

# Single search query (no LLM generation)
python -m hybrid_search.cli search "wireless headphones with long battery"

# Start the REST API
python -m hybrid_search.cli serve
# → http://localhost:8000/docs
```

### 5. Run tests (no services needed)

```bash
python run_tests.py           # all 37 tests
python run_tests.py -v        # with detail output
python run_tests.py fusion    # filter by keyword
```

## REST API

All endpoints accept `X-Tenant-Id: <tenant>` header (defaults to `"default"`).

| Method | Path | Description |
|---|---|---|
| GET  | `/health` | Liveness probe |
| GET  | `/stats` | Index counts + schema info |
| POST | `/search` | Hybrid search (no generation) |
| POST | `/chat` | RAG chat with history |
| POST | `/chat/reset` | Clear conversation history |
| POST | `/tenants/{id}` | Provision a new tenant |
| DELETE | `/tenants/{id}` | Delete all tenant data |
| POST | `/ingest/text` | Index raw text strings |
| POST | `/ingest/db/{table}` | Sync a DB table |

### Example requests

```bash
# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -H "X-Tenant-Id: acme" \
  -d '{"query": "products under $50 with high ratings", "top_k": 5}'

# Chat (streaming)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-Tenant-Id: acme" \
  -d '{"query": "What is the return policy?", "stream": true}'

# Create tenant
curl -X POST http://localhost:8000/tenants/acme

# Sync DB table for tenant
curl -X POST http://localhost:8000/ingest/db/products \
  -H "X-Tenant-Id: acme"
```

## Switching the LLM backend

```bash
# .env — pick one:

# Self-hosted Ollama (default, free)
LLM_BACKEND=ollama
OLLAMA_MODEL=llama3.1          # or mistral, qwen2.5, gemma2, phi3

# Anthropic Claude (requires API key)
LLM_BACKEND=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# OpenAI (requires API key)
LLM_BACKEND=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

## Scaling to millions of documents

### Qdrant
```yaml
# docker-compose.yml — horizontal shard scaling
qdrant:
  image: qdrant/qdrant:v1.9.2
  environment:
    QDRANT__CLUSTER__ENABLED: "true"
# Add more qdrant nodes; Qdrant handles shard distribution automatically.
```

### Quickwit
```bash
# Quickwit supports object storage backends (S3, GCS, Azure) natively.
# Set QW_DEFAULT_INDEX_ROOT_URI=s3://your-bucket/indexes in the Quickwit container.
# This decouples storage from compute — add more Quickwit searcher nodes freely.
```

### Embeddings
Replace sentence-transformers with a dedicated GPU embedding service:
```bash
# Text Embeddings Inference (HuggingFace TEI) — runs on GPU, serves HTTP API
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:latest \
  --model-id BAAI/bge-large-en-v1.5
```
Then set `EMBED_MODEL=http://localhost:8080` (update `embedder.py` to call the HTTP API).

## Project structure

```
hybrid_search/
├── core/             models, config, local embedder
├── indexes/          qdrant_index.py, quickwit_index.py
├── ingestion/        doc_pipeline.py, schema_registry.py, cdc_worker.py
├── retrieval/        engine.py, nl2sql.py, fusion.py, reranker.py, query_router.py
├── generation/       llm_client.py, prompt_builder.py, citations.py
└── api/              FastAPI server (multi-tenant REST)

data/
├── sample_docs/      markdown sample documents
├── sample_db/        SQLite sample database (created by create_sample_db.py)
└── create_sample_db.py

docker-compose.yml    Qdrant + Quickwit + Ollama + Redpanda
Dockerfile
run_tests.py          37-test suite, no external services needed
```

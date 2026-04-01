"""FastAPI REST server — multi-tenant, self-hosted."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(
    title="Self-Hosted Hybrid Search API",
    description="Vector (Qdrant) + BM25 (Quickwit) + NL-to-SQL, multi-tenant, zero external APIs",
    version="2.0.0",
)

_system = None


def get_system():
    global _system
    if _system is None:
        from ..search_system import SearchSystem
        _system = SearchSystem()
    return _system


# ── Pydantic models ────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    filters: dict | None = None


class ChatRequest(BaseModel):
    query: str
    stream: bool = False


class IngestTextRequest(BaseModel):
    texts: list[str]
    source_id: str = "api_ingest"


class SearchHit(BaseModel):
    id: str
    text: str
    source_type: str
    source_id: str
    score: float
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    query_rewritten: str
    hits: list[SearchHit]
    sql_rows: list[dict] | None = None
    sql_explanation: str | None = None


class ChatOut(BaseModel):
    answer: str
    sources: list[dict]
    query_rewritten: str
    sql_rows: list[dict] | None = None


class IngestOut(BaseModel):
    added: int
    updated: int
    deleted: int
    skipped: int
    errors: list[str]
    summary: str


class StatsOut(BaseModel):
    tenant_id: str
    vector_chunks: int
    bm25_chunks: int
    schema_tables: int
    history_turns: int
    llm_backend: str


# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    await get_system().startup()


# ── Tenant header helper ───────────────────────────────────────────────────────

def _tenant(x_tenant_id: str | None = None) -> str:
    return x_tenant_id or "default"


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats", response_model=StatsOut)
async def stats(x_tenant_id: str | None = Header(default=None)):
    s = await get_system().stats(_tenant(x_tenant_id))
    return StatsOut(**s)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest, x_tenant_id: str | None = Header(default=None)):
    tenant = _tenant(x_tenant_id)
    rewritten, results, sql = await get_system().search(req.query, tenant, req.top_k, req.filters)
    hits = [
        SearchHit(
            id=r.chunk.id, text=r.chunk.text, source_type=r.chunk.source_type.value,
            source_id=r.chunk.source_id, score=round(r.final_score, 4),
            metadata=r.chunk.metadata,
        )
        for r in results
    ]
    return SearchResponse(
        query_rewritten=rewritten,
        hits=hits,
        sql_rows=sql.rows if sql else None,
        sql_explanation=sql.explanation if sql else None,
    )


@app.post("/chat", response_model=ChatOut)
async def chat(req: ChatRequest, x_tenant_id: str | None = Header(default=None)):
    tenant = _tenant(x_tenant_id)
    system = get_system()

    if req.stream:
        collected = []
        async def _gen():
            async for chunk in await system.chat(req.query, tenant, stream=True):
                collected.append(chunk)
                yield chunk
            await system.record_turn(req.query, "".join(collected), tenant)
        return StreamingResponse(_gen(), media_type="text/plain")

    response = await system.chat(req.query, tenant)
    return ChatOut(
        answer=response.answer,
        sources=response.sources,
        query_rewritten=response.query_rewritten,
        sql_rows=response.sql_result.rows if response.sql_result else None,
    )


@app.post("/chat/reset")
async def reset_chat(x_tenant_id: str | None = Header(default=None)):
    get_system().reset_history(_tenant(x_tenant_id))
    return {"status": "history cleared"}


@app.post("/tenants/{tenant_id}")
async def create_tenant(tenant_id: str):
    await get_system().create_tenant(tenant_id)
    return {"tenant_id": tenant_id, "status": "created"}


@app.delete("/tenants/{tenant_id}")
async def delete_tenant(tenant_id: str):
    await get_system().delete_tenant(tenant_id)
    return {"tenant_id": tenant_id, "status": "deleted"}


@app.post("/ingest/text", response_model=IngestOut)
async def ingest_text(req: IngestTextRequest, x_tenant_id: str | None = Header(default=None)):
    r = await get_system().ingest_texts(req.texts, req.source_id, _tenant(x_tenant_id))
    return IngestOut(**r.__dict__, summary=r.summary())


@app.post("/ingest/db/{table}", response_model=IngestOut)
async def ingest_db_table(table: str, x_tenant_id: str | None = Header(default=None)):
    n = await get_system().sync_db_table(table, _tenant(x_tenant_id))
    r_out = {"added": n, "updated": 0, "deleted": 0, "skipped": 0, "errors": [], "summary": f"+{n} added"}
    return IngestOut(**r_out)


def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)

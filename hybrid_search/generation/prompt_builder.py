"""Build LLM prompts from retrieved chunks + SQL results + chat history."""
from __future__ import annotations

import json
from ..core.models import SearchResult, SQLQueryResult, ChatMessage, SourceType

SYSTEM_PROMPT = """\
You are a knowledgeable assistant with access to a curated knowledge base.

When answering:
1. Base your answer ONLY on the provided context passages and structured data below.
2. If the context is insufficient, say so — do not invent facts.
3. Cite document sources inline using [Source N] notation.
4. When SQL query results are provided, treat them as authoritative structured data.
5. Be concise and accurate.
"""


def build_rag_prompt(
    query: str,
    results: list[SearchResult],
    sql_result: SQLQueryResult | None = None,
    chat_history: list[ChatMessage] | None = None,
) -> tuple[str, list[dict]]:
    parts: list[str] = []

    if results:
        parts.append("## Context passages")
        for i, r in enumerate(results, 1):
            label = _source_label(r.chunk)
            parts.append(f"[Source {i}] ({label}, score={r.final_score:.3f})\n{r.chunk.text}")

    if sql_result and sql_result.rows:
        parts.append("## Structured database results")
        parts.append(f"Query explanation: {sql_result.explanation}")
        parts.append(f"SQL: {sql_result.sql}")
        rows_text = json.dumps(sql_result.rows[:20], indent=2, default=str)
        parts.append(f"Rows ({len(sql_result.rows)} total):\n{rows_text}")

    system = SYSTEM_PROMPT
    if parts:
        system += "\n\n" + "\n\n---\n\n".join(parts)

    messages: list[dict] = []
    for msg in (chat_history or []):
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": query})

    return system, messages


def _source_label(chunk) -> str:
    if chunk.source_type == SourceType.SQL_ROW:
        table = chunk.metadata.get("table", chunk.source_id)
        pk    = chunk.metadata.get("pk", "?")
        return f"DB:{table} pk={pk}"
    fname = chunk.metadata.get("filename", chunk.source_id)
    cidx  = chunk.metadata.get("chunk_index", "?")
    return f"Doc:{fname} §{cidx}"

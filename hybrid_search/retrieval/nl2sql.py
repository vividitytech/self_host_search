"""
NL-to-SQL translator — converts natural language to SQL and executes it
directly on the existing database. No row serialization, no data duplication.

LLM backend is configurable:
  - Ollama (default, self-hosted, free) — llama3.1, mistral, qwen2.5
  - Anthropic Claude (optional, requires API key)
  - OpenAI (optional, requires API key)
"""
from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from dataclasses import dataclass

from ..core.models import SQLQueryResult, get_config
from ..ingestion.schema_registry import SchemaRegistry


SYSTEM_PROMPT = """\
You are an expert SQL query generator. Convert the user's natural language question \
into a valid, read-only SQL SELECT query using only the schema provided.

Rules:
1. ONLY generate SELECT statements. NEVER INSERT, UPDATE, DELETE, DROP, or DDL.
2. Use ONLY table and column names that appear exactly in the schema.
3. For SQLite use ? placeholders; for PostgreSQL use $1, $2...
4. Always include LIMIT 100 unless the user asks for more.
5. If the question cannot be answered from this schema, return {"sql": null}.

Respond ONLY with JSON (no markdown fences, no prose outside JSON):
{"sql": "SELECT ...", "params": [], "explanation": "one sentence", "tables_used": ["t1"]}
"""

_UNSAFE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|GRANT|REVOKE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


def _validate(sql: str, registry: SchemaRegistry) -> bool:
    s = sql.strip().upper()
    if not (s.startswith("SELECT") or s.startswith("WITH")):
        return False
    if _UNSAFE.search(sql):
        return False
    known = {t.lower() for t in registry.table_names}
    return not known or any(t in sql.lower() for t in known)


class NLToSQLTranslator:
    """
    Translates natural language to SQL using the configured LLM backend.
    Executes the SQL directly on SQLite (dev) or PostgreSQL (prod).
    """

    def __init__(self, schema_registry: SchemaRegistry) -> None:
        self.registry = schema_registry

    async def translate_and_execute(self, query: str) -> SQLQueryResult | None:
        result = await self._translate(query)
        if result is None:
            return None
        return await self._execute(result)

    async def _translate(self, query: str) -> SQLQueryResult | None:
        if not self.registry.is_loaded():
            return None

        schema_text = self.registry.render_for_prompt()
        cfg = get_config()
        user_msg = f"Dialect: {cfg.db_dialect}\n\nSchema:\n{schema_text}\n\nQuestion: {query}"

        loop = asyncio.get_event_loop()
        raw = await loop.run_in_executor(None, self._call_llm, user_msg)
        if raw is None:
            return None

        try:
            raw = re.sub(r"^```[a-z]*\n?|```$", "", raw, flags=re.MULTILINE).strip()
            parsed = json.loads(raw)
        except Exception:
            return None

        sql = parsed.get("sql")
        if not sql or not _validate(sql, self.registry):
            return None

        return SQLQueryResult(
            sql=sql,
            rows=[],
            explanation=parsed.get("explanation", ""),
            table_names=parsed.get("tables_used", []),
        )

    def _call_llm(self, user_msg: str) -> str | None:
        """Synchronous LLM call — dispatched via executor so it doesn't block the loop."""
        cfg = get_config()
        try:
            if cfg.llm_backend == "ollama":
                return self._call_openai_compat(
                    base_url=f"{cfg.ollama_base_url}/v1",
                    model=cfg.ollama_model,
                    api_key="ollama",   # Ollama doesn't check the key
                    user_msg=user_msg,
                )
            elif cfg.llm_backend == "openai":
                return self._call_openai_compat(
                    base_url="https://api.openai.com/v1",
                    model=cfg.openai_model,
                    api_key=cfg.openai_api_key,
                    user_msg=user_msg,
                )
            elif cfg.llm_backend == "anthropic":
                import anthropic
                client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
                resp = client.messages.create(
                    model=cfg.anthropic_model,
                    max_tokens=512,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_msg}],
                )
                return resp.content[0].text
        except Exception:
            return None

    @staticmethod
    def _call_openai_compat(base_url: str, model: str, api_key: str, user_msg: str) -> str | None:
        from openai import OpenAI
        client = OpenAI(base_url=base_url, api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            max_tokens=512,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        )
        return resp.choices[0].message.content

    async def _execute(self, result: SQLQueryResult) -> SQLQueryResult:
        cfg = get_config()
        if cfg.db_dialect == "sqlite":
            loop = asyncio.get_event_loop()
            rows = await loop.run_in_executor(None, self._exec_sqlite, result.sql)
        else:
            rows = await self._exec_postgres(result.sql)
        result.rows = rows
        return result

    def _exec_sqlite(self, sql: str) -> list[dict]:
        cfg = get_config()
        conn = sqlite3.connect(cfg.sqlite_path)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute(sql)
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

    async def _exec_postgres(self, sql: str) -> list[dict]:
        import asyncpg
        cfg = get_config()
        conn = await asyncpg.connect(cfg.db_url)
        try:
            rows = await asyncio.wait_for(conn.fetch(sql), timeout=5.0)
            return [dict(r) for r in rows]
        finally:
            await conn.close()

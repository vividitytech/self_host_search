"""
CDC worker — Debezium → Redpanda (self-hosted Kafka) → Qdrant + Quickwit.
Only embeds a lightweight row summary. Full data stays in your DB.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, TYPE_CHECKING

from ..core.models import Chunk, SourceType
from ..core.embedder import get_embedder

if TYPE_CHECKING:
    from ..indexes.faiss_index import FaissIndex
    from ..indexes.bm25_index import BM25Index
    from ..ingestion.schema_registry import SchemaRegistry

logger = logging.getLogger(__name__)


def build_row_summary(table: str, row: dict[str, Any], max_cols: int = 10) -> str:
    """Build a minimal semantic summary of a DB row. NOT a JSON dump."""
    pairs = [f"{k}={v}" for k, v in list(row.items())[:max_cols] if v is not None]
    return f"{table}: {', '.join(pairs)}"


def _pk(row: dict, table: str = "") -> str:
    for k in ("id", "pk", "uuid", f"{table}_id"):
        if k in row:
            return str(row[k])
    return str(abs(hash(json.dumps(row, sort_keys=True, default=str))))[:12]


class CDCWorker:
    """
    Consumes Debezium events from Redpanda (self-hosted Kafka-compatible).
    Updates Qdrant + Quickwit on INSERT/UPDATE/DELETE.
    Full row data stays in the DB — only a summary string is indexed.
    """

    def __init__(
        self,
        faiss: "FaissIndex",
        bm25: "BM25Index",
        kafka_bootstrap: str = "localhost:9092",
        topic_prefix: str    = "dbserver1.public",
        group_id: str        = "hybrid-search-cdc",
        tenant_id: str       = "default",
    ) -> None:
        self.faiss   = faiss
        self.bm25    = bm25
        self.kafka_bootstrap  = kafka_bootstrap
        self.topic_prefix     = topic_prefix
        self.group_id         = group_id
        self.tenant_id        = tenant_id
        self.embedder         = get_embedder()

    async def run(self) -> None:
        """Start consuming. Runs until cancelled."""
        from aiokafka import AIOKafkaConsumer
        consumer = AIOKafkaConsumer(
            bootstrap_servers=self.kafka_bootstrap,
            group_id=self.group_id,
            value_deserializer=lambda v: v,
            auto_offset_reset="earliest",
        )
        await consumer.start()
        consumer.subscribe(pattern=re.compile(f"^{re.escape(self.topic_prefix)}\\..+"))
        logger.info("CDC worker listening on %s.*", self.topic_prefix)
        try:
            async for msg in consumer:
                try:
                    await self._handle(msg.value)
                except Exception as e:
                    logger.error("CDC error: %s", e)
        except asyncio.CancelledError:
            pass
        finally:
            await consumer.stop()

    async def _handle(self, raw: bytes) -> None:
        try:
            payload = json.loads(raw)
            event   = payload.get("payload", payload)
        except Exception:
            return

        op    = event.get("op")
        after = event.get("after")
        before = event.get("before")
        table  = event.get("source", {}).get("table", "unknown")

        if op == "d" and before:
            cid = f"{table}::{_pk(before, table)}"
            await asyncio.gather(
                self.faiss.delete([cid], self.tenant_id),
                self.bm25.delete([cid], self.tenant_id),
            )
        elif op in ("c", "u", "r") and after:
            pk  = _pk(after, table)
            cid = f"{table}::{pk}"
            chunk = Chunk(
                id=cid,
                text=build_row_summary(table, after),
                source_type=SourceType.SQL_ROW,
                source_id=table,
                tenant_id=self.tenant_id,
                metadata={"table": table, "pk": pk},
            )
            emb = await self.embedder.aembed_one(chunk.text)
            await asyncio.gather(
                self.faiss.upsert([chunk], [emb], self.tenant_id),
                self.bm25.upsert([chunk], self.tenant_id),
            )

    async def sync_table_sqlite(self, db_path: str, table: str) -> int:
        """Initial backfill from SQLite without Kafka."""
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(f"SELECT * FROM [{table}]")
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()

        chunks = [
            Chunk(
                id=f"{table}::{_pk(row, table)}",
                text=build_row_summary(table, row),
                source_type=SourceType.SQL_ROW,
                source_id=table,
                tenant_id=self.tenant_id,
                metadata={"table": table, "pk": _pk(row, table)},
            )
            for row in rows
        ]
        if not chunks:
            return 0

        for i in range(0, len(chunks), 64):
            batch = chunks[i : i + 64]
            embs = await self.embedder.aembed_batch([c.text for c in batch])
            await asyncio.gather(
                self.faiss.upsert(batch, embs, self.tenant_id),
                self.bm25.upsert(batch, self.tenant_id),
            )
        return len(chunks)

"""Async document ingestion pipeline with incremental fingerprint updates."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.models import Chunk, SourceType, get_config
from ..core.embedder import get_embedder

if TYPE_CHECKING:
    from ..indexes.faiss_index import FaissIndex
    from ..indexes.bm25_index import BM25Index

BATCH_SIZE = 64

# ── Fingerprint registry ──────────────────────────────────────────────────────

class FileRegistry:
    def __init__(self, path: str = ".index_registry.json") -> None:
        self._path = Path(path)
        self._data: dict = {}
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text())
            except Exception:
                self._data = {}

    def get(self, sid: str) -> dict | None:
        return self._data.get(sid)

    def record(self, sid: str, content_hash: str, chunk_ids: list[str]) -> None:
        self._data[sid] = {"hash": content_hash, "chunk_ids": chunk_ids, "mtime": time.time()}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2))
        tmp.replace(self._path)

    def remove(self, sid: str) -> list[str]:
        rec = self._data.pop(sid, None)
        if rec:
            self._path.write_text(json.dumps(self._data, indent=2))
            return rec.get("chunk_ids", [])
        return []

    def all_source_ids(self) -> set[str]:
        return set(self._data.keys())


# ── Chunker ───────────────────────────────────────────────────────────────────

def _hash_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while buf := f.read(1 << 20):
            h.update(buf)
    return h.hexdigest()


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text) if p.strip()]


def chunk_text(
    text: str,
    source_id: str,
    source_type: SourceType,
    metadata: dict,
    tenant_id: str = "default",
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    sentences = _split_sentences(text)
    chunks: list[Chunk] = []
    cur_sents: list[str] = []
    cur_words: list[str] = []
    idx = 0

    def flush():
        nonlocal idx
        if not cur_words:
            return
        chunks.append(Chunk(
            id=f"{source_id}::chunk_{idx}",
            text=" ".join(cur_sents),
            source_type=source_type,
            source_id=source_id,
            tenant_id=tenant_id,
            metadata={"chunk_index": idx, "word_count": len(cur_words), **metadata},
        ))
        idx += 1

    for sent in sentences:
        words = sent.split()
        if len(cur_words) + len(words) > chunk_size and cur_words:
            flush()
            ov_s, ov_w = [], []
            for s in reversed(cur_sents):
                w = s.split()
                if len(ov_w) + len(w) <= overlap:
                    ov_s.insert(0, s); ov_w = w + ov_w
                else:
                    break
            cur_sents, cur_words = ov_s, ov_w
        cur_sents.append(sent); cur_words.extend(words)
    flush()
    return chunks


def load_file(path: Path) -> str | None:
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader
            return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
        if suffix in (".html", ".htm"):
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            for tag in soup(["script","style","nav","footer"]): tag.decompose()
            return soup.get_text(separator="\n")
        if suffix in (".md", ".txt", ".rst"):
            return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


SUPPORTED = {".pdf", ".html", ".htm", ".md", ".txt", ".rst"}


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class IngestResult:
    added: int = 0; updated: int = 0; deleted: int = 0; skipped: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.updated or self.deleted)

    def summary(self) -> str:
        parts = [f"+{self.added} added", f"~{self.updated} updated",
                 f"-{self.deleted} deleted", f"={self.skipped} skipped"]
        if self.errors: parts.append(f"⚠ {len(self.errors)} errors")
        return "  |  ".join(parts)


# ── Pipeline ──────────────────────────────────────────────────────────────────

class DocumentPipeline:
    """Async incremental ingestion: docs → chunk → embed → Qdrant + Quickwit."""

    def __init__(
        self,
        faiss: "FaissIndex",
        bm25: "BM25Index",
        registry_path: str = ".index_registry.json",
    ) -> None:
        self.faiss   = faiss
        self.bm25    = bm25
        self.registry = FileRegistry(registry_path)
        self.embedder = get_embedder()

    async def ingest_directory(
        self,
        docs_dir: Path,
        tenant_id: str = "default",
        incremental: bool = True,
    ) -> IngestResult:
        result = IngestResult()
        docs_dir = docs_dir.resolve()
        paths = [p for p in docs_dir.rglob("*") if p.suffix.lower() in SUPPORTED and p.is_file()]
        seen: set[str] = set()

        for path in paths:
            sid = str(path)
            seen.add(sid)
            content_hash = _hash_file(path)
            rec = self.registry.get(sid) if incremental else None

            if rec and rec["hash"] == content_hash:
                result.skipped += 1
                continue

            if rec:
                await self._delete_chunks(rec["chunk_ids"], tenant_id)
                result.deleted += len(rec["chunk_ids"])

            text = load_file(path)
            if not text or not text.strip():
                result.errors.append(f"Empty/unreadable: {path.name}")
                continue

            chunks = chunk_text(text, sid, SourceType.DOCUMENT,
                                {"filename": path.name, "extension": path.suffix},
                                tenant_id=tenant_id)
            n = await self._flush(chunks, tenant_id)
            self.registry.record(sid, content_hash, [c.id for c in chunks])

            if rec: result.updated += n
            else:   result.added   += n

        if incremental:
            for sid in self.registry.all_source_ids() - seen:
                if sid.startswith(str(docs_dir)):
                    stale = self.registry.remove(sid)
                    if stale:
                        await self._delete_chunks(stale, tenant_id)
                        result.deleted += len(stale)

        return result

    async def ingest_texts(
        self,
        texts: list[str],
        source_id: str = "inline",
        tenant_id: str = "default",
    ) -> IngestResult:
        result = IngestResult()
        all_chunks: list[Chunk] = []
        for i, text in enumerate(texts):
            all_chunks.extend(chunk_text(text, f"{source_id}_{i}", SourceType.API, {}, tenant_id))
        result.added = await self._flush(all_chunks, tenant_id)
        return result

    async def watch(self, docs_dir: Path, tenant_id: str = "default", interval: float = 30.0) -> None:
        from rich.console import Console
        console = Console()
        console.print(f"[green]Watching[/] {docs_dir} every {interval}s — Ctrl-C to stop")
        while True:
            try:
                r = await self.ingest_directory(docs_dir, tenant_id, incremental=True)
                if r.has_changes:
                    console.print(f"  {r.summary()}")
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                return

    async def _flush(self, chunks: list[Chunk], tenant_id: str) -> int:
        if not chunks:
            return 0
        total = 0
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            embeddings = await self.embedder.aembed_batch([c.text for c in batch])
            await asyncio.gather(
                self.faiss.upsert(batch, embeddings, tenant_id),
                self.bm25.upsert(batch, tenant_id),
            )
            total += len(batch)
        return total

    async def _delete_chunks(self, ids: list[str], tenant_id: str) -> None:
        if ids:
            await asyncio.gather(
                self.faiss.delete(ids, tenant_id),
                self.bm25.delete(ids, tenant_id),
            )

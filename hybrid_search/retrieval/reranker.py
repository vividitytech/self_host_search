"""Cross-encoder reranker (local, no API key)."""
from __future__ import annotations
import asyncio
from ..core.models import SearchResult

class Reranker:
    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self) -> None:
        self._model = None

    def _load(self) -> bool:
        if self._model is not None:
            return True
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.MODEL, max_length=512)
            return True
        except Exception:
            return False

    async def rerank(self, query: str, results: list[SearchResult], top_k: int | None = None) -> list[SearchResult]:
        if not results:
            return results
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync, query, results, top_k)

    def _sync(self, query: str, results: list[SearchResult], top_k: int | None) -> list[SearchResult]:
        if not self._load():
            ranked = sorted(results, key=lambda r: r.rrf_score, reverse=True)
            return ranked[:top_k] if top_k else ranked
        scores = self._model.predict([(query, r.chunk.text) for r in results])
        for r, s in zip(results, scores):
            r.rerank_score = float(s)
        ranked = sorted(results, key=lambda r: r.rerank_score, reverse=True)
        return ranked[:top_k] if top_k else ranked

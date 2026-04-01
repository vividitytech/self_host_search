"""Local embedder using sentence-transformers — no API key, runs on CPU or GPU."""
from __future__ import annotations

import asyncio
from .models import get_config


class Embedder:
    """sentence-transformers local embedder. Thread-safe, singleton model."""

    def __init__(self) -> None:
        cfg = get_config()
        self._model_name  = cfg.embed_model
        self._batch_size  = cfg.embed_batch_size
        self._model       = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(self._model_name)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self._load()
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            vecs = self._model.encode(
                batch,
                show_progress_bar=False,
                normalize_embeddings=True,
                batch_size=self._batch_size,
            )
            all_vecs.extend(vecs.tolist())
        return all_vecs

    def embed_one(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    async def aembed_batch(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_batch, texts)

    async def aembed_one(self, text: str) -> list[float]:
        vecs = await self.aembed_batch([text])
        return vecs[0]

    @property
    def dimension(self) -> int:
        self._load()
        return self._model.get_sentence_embedding_dimension()


_embedder: Embedder | None = None

def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder

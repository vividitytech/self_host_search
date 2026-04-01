"""Self-hosted hybrid search — Qdrant + Quickwit + Ollama. Zero external API accounts."""
from .core.models import (
    Config, Chunk, SearchResult, SQLQueryResult,
    ChatMessage, ChatResponse, SourceType, get_config, reset_config,
)
from .core.embedder import Embedder, get_embedder

__all__ = [
    "SearchSystem",
    "Config", "Chunk", "SearchResult", "SQLQueryResult",
    "ChatMessage", "ChatResponse", "SourceType",
    "get_config", "reset_config", "Embedder", "get_embedder",
]


def __getattr__(name: str):
    if name == "SearchSystem":
        from .search_system import SearchSystem
        return SearchSystem
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

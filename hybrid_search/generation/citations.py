"""Extract [Source N] citations from generated answers."""
from __future__ import annotations
import re
from typing import Any
from ..core.models import SearchResult

def extract_citations(answer: str, results: list[SearchResult]) -> list[dict[str, Any]]:
    cited: set[int] = set()
    for m in re.finditer(r"\[Source\s+(\d+)\]", answer, re.IGNORECASE):
        idx = int(m.group(1))
        if 1 <= idx <= len(results):
            cited.add(idx)
    sources = []
    for idx in sorted(cited):
        r = results[idx - 1]
        sources.append({
            "index":        idx,
            "source_type":  r.chunk.source_type.value,
            "source_id":    r.chunk.source_id,
            "text_preview": r.chunk.text[:200] + ("…" if len(r.chunk.text) > 200 else ""),
            "score":        round(r.final_score, 4),
            "metadata":     r.chunk.metadata,
        })
    return sources

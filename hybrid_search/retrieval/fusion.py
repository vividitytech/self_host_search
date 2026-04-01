"""RRF fusion."""
from __future__ import annotations
from ..core.models import SearchResult, get_config

def reciprocal_rank_fusion(
    *ranked_lists: list[SearchResult],
    k: float | None = None,
    weights: list[float] | None = None,
) -> list[SearchResult]:
    cfg = get_config()
    k = k if k is not None else cfg.rrf_k
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    merged: dict[str, SearchResult] = {}
    for results, weight in zip(ranked_lists, weights):
        for rank, result in enumerate(results, 1):
            cid = result.chunk.id
            contrib = weight / (k + rank)
            if cid not in merged:
                merged[cid] = SearchResult(
                    chunk=result.chunk,
                    vector_score=result.vector_score,
                    bm25_score=result.bm25_score,
                    rrf_score=contrib,
                )
            else:
                merged[cid].rrf_score  += contrib
                merged[cid].vector_score = max(merged[cid].vector_score, result.vector_score)
                merged[cid].bm25_score   = max(merged[cid].bm25_score,   result.bm25_score)
    return sorted(merged.values(), key=lambda r: r.rrf_score, reverse=True)

def normalize_scores(results: list[SearchResult]) -> list[SearchResult]:
    if not results:
        return results
    lo = min(r.rrf_score for r in results)
    hi = max(r.rrf_score for r in results)
    span = hi - lo or 1.0
    for r in results:
        r.rrf_score = (r.rrf_score - lo) / span
    return results

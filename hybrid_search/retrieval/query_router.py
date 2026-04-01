"""Query intent classifier and rewriter."""
from __future__ import annotations
import re
from dataclasses import dataclass

@dataclass
class QueryIntent:
    needs_semantic: bool = True
    needs_fulltext: bool = True
    needs_sql: bool      = False
    rewritten: str       = ""

_SQL_SIGNALS = re.compile(
    r"\b(count|total|sum|average|avg|how many|list all|show all|"
    r"maximum|minimum|max|min|between|greater than|less than|"
    r"group by|order by|rank|top \d+|bottom \d+|where|filter)\b",
    re.IGNORECASE,
)
_PRONOUN_RE = re.compile(r"^(it|that|this|those|these|they|them)\b", re.IGNORECASE)

class QueryRouter:
    def route(self, query: str, chat_history: list[dict] | None = None) -> QueryIntent:
        query = re.sub(r"\s+", " ", query).strip()
        query = re.sub(r"[!.,;:]+$", "", query)
        if _PRONOUN_RE.match(query):
            for msg in reversed(chat_history or []):
                if msg.get("role") == "assistant":
                    context = msg["content"][:60].strip().rstrip(".,;:")
                    query = f"{context} — {query}"
                    break
        return QueryIntent(
            needs_semantic=True,
            needs_fulltext=True,
            needs_sql=bool(_SQL_SIGNALS.search(query)),
            rewritten=query,
        )

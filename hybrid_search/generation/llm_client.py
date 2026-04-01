"""
LLM client — pluggable backend: Ollama (self-hosted, free), Anthropic, or OpenAI.

Ollama is the default — runs on your own server, no API key, no billing.
  docker run -d -p 11434:11434 ollama/ollama
  docker exec ollama ollama pull llama3.1

Switch backends via LLM_BACKEND env var: ollama | anthropic | openai
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

from ..core.models import (
    ChatMessage, ChatResponse, SearchResult, SQLQueryResult, get_config,
)
from .prompt_builder import build_rag_prompt
from .citations import extract_citations


class LLMClient:
    def __init__(self) -> None:
        self._cfg = get_config()

    async def generate(
        self,
        query: str,
        results: list[SearchResult],
        sql_result: SQLQueryResult | None = None,
        chat_history: list[ChatMessage] | None = None,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        system, messages = build_rag_prompt(query, results, sql_result, chat_history)
        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(
            None, lambda: self._call(system, messages, max_tokens)
        )
        return ChatResponse(
            answer=answer,
            sources=extract_citations(answer, results),
            sql_result=sql_result,
            query_rewritten=query,
            results=results,
        )

    async def generate_stream(
        self,
        query: str,
        results: list[SearchResult],
        sql_result: SQLQueryResult | None = None,
        chat_history: list[ChatMessage] | None = None,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Yield text chunks. Uses run_in_executor to avoid blocking the loop."""
        system, messages = build_rag_prompt(query, results, sql_result, chat_history)
        cfg = self._cfg

        if cfg.llm_backend == "anthropic":
            # Anthropic supports native streaming
            import anthropic
            client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
            with client.messages.stream(
                model=cfg.anthropic_model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
            ) as stream:
                for text in stream.text_stream:
                    yield text
        else:
            # Ollama / OpenAI both support OpenAI-style streaming
            from openai import OpenAI
            base_url = (
                f"{cfg.ollama_base_url}/v1" if cfg.llm_backend == "ollama"
                else "https://api.openai.com/v1"
            )
            api_key = "ollama" if cfg.llm_backend == "ollama" else cfg.openai_api_key
            model   = cfg.ollama_model if cfg.llm_backend == "ollama" else cfg.openai_model

            client = OpenAI(base_url=base_url, api_key=api_key)
            msgs = [{"role": "system", "content": system}] + messages
            with client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=msgs,
                stream=True,
            ) as stream:
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield delta

    def _call(self, system: str, messages: list[dict], max_tokens: int) -> str:
        cfg = self._cfg
        if cfg.llm_backend == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
            resp = client.messages.create(
                model=cfg.anthropic_model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
            )
            return resp.content[0].text

        # Ollama or OpenAI (same API shape)
        from openai import OpenAI
        base_url = (
            f"{cfg.ollama_base_url}/v1" if cfg.llm_backend == "ollama"
            else "https://api.openai.com/v1"
        )
        api_key = "ollama" if cfg.llm_backend == "ollama" else cfg.openai_api_key
        model   = cfg.ollama_model if cfg.llm_backend == "ollama" else cfg.openai_model

        client = OpenAI(base_url=base_url, api_key=api_key)
        msgs = [{"role": "system", "content": system}] + messages
        resp = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=msgs,
        )
        return resp.choices[0].message.content or ""

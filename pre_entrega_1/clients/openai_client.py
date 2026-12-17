"""Cliente asíncrono para OpenAI usando `AsyncOpenAI`."""

from __future__ import annotations

from typing import AsyncIterator, Sequence

import openai
from openai import AsyncOpenAI

from clients.base import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class OpenAIClient(BaseLLMClient):
    """Implementación de `BaseLLMClient` sobre la API de chat de OpenAI."""

    provider = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,  # los reintentos los maneja esta clase
        )

    @property
    def retryable_exceptions(self) -> tuple[type[BaseException], ...]:
        return (
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        )

    async def _generate_once(
        self, messages: Sequence[ChatMessage], config: ModelConfig
    ) -> str:
        respuesta = await self._client.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        contenido = respuesta.choices[0].message.content
        return contenido or ""

    async def _stream_once(
        self, messages: Sequence[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            stream=True,
        )
        async for evento in stream:
            if not evento.choices:
                continue
            delta = evento.choices[0].delta.content
            if delta:
                yield delta

    async def aclose(self) -> None:
        await self._client.close()

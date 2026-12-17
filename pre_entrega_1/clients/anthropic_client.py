"""Cliente asíncrono para Anthropic usando `AsyncAnthropic`."""

from __future__ import annotations

from typing import AsyncIterator, Sequence

import anthropic
from anthropic import AsyncAnthropic

from clients.base import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class AnthropicClient(BaseLLMClient):
    """Implementación de `BaseLLMClient` sobre la API de mensajes de Anthropic.

    Anthropic no acepta mensajes `system` dentro de la lista: se extraen y se
    envían en el parámetro `system`.
    """

    provider = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        self._client = AsyncAnthropic(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,  # los reintentos los maneja esta clase
        )

    @property
    def retryable_exceptions(self) -> tuple[type[BaseException], ...]:
        return (
            anthropic.RateLimitError,
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
            anthropic.InternalServerError,
        )

    @staticmethod
    def _split_messages(
        messages: Sequence[ChatMessage],
    ) -> tuple[str | None, list[dict[str, str]]]:
        sistema = "\n\n".join(
            m.content for m in messages if m.role == "system"
        ) or None
        conversacion = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        if not conversacion:
            conversacion = [{"role": "user", "content": "Hola"}]
        return sistema, conversacion

    async def _generate_once(
        self, messages: Sequence[ChatMessage], config: ModelConfig
    ) -> str:
        sistema, conversacion = self._split_messages(messages)
        parametros: dict = {
            "model": self.model,
            "messages": conversacion,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if sistema:
            parametros["system"] = sistema

        respuesta = await self._client.messages.create(**parametros)
        return "".join(
            bloque.text for bloque in respuesta.content if bloque.type == "text"
        )

    async def _stream_once(
        self, messages: Sequence[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        sistema, conversacion = self._split_messages(messages)
        parametros: dict = {
            "model": self.model,
            "messages": conversacion,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if sistema:
            parametros["system"] = sistema

        async with self._client.messages.stream(**parametros) as stream:
            async for fragmento in stream.text_stream:
                if fragmento:
                    yield fragmento

    async def aclose(self) -> None:
        await self._client.close()

"""Gestor de proveedores: elige el cliente según `LLM_PROVIDER` del .env."""

from __future__ import annotations

import os
from typing import AsyncIterator, Sequence

from clients.anthropic_client import AnthropicClient
from clients.base import BaseLLMClient
from clients.openai_client import OpenAIClient
from schemas import ChatMessage, ModelConfig

PROVIDER_CLASSES: dict[str, type[BaseLLMClient]] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
}

from provider_config import DEFAULT_MODELS, DEFAULT_PROVIDER, seleccionar_proveedor


class AsyncLLMManager:
    """Devuelve y encapsula el cliente del proveedor configurado.

    Uso:
        manager = AsyncLLMManager()
        texto = await manager.generate(messages, ModelConfig())
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        **client_kwargs,
    ) -> None:
        self.provider, self.model = seleccionar_proveedor(provider, model)
        self._client: BaseLLMClient = PROVIDER_CLASSES[self.provider](
            self.model, **client_kwargs
        )

    # ------------------------------------------------------------- acceso

    @property
    def client(self) -> BaseLLMClient:
        return self._client

    @classmethod
    def from_env(cls) -> "AsyncLLMManager":
        """Construye el gestor leyendo `LLM_PROVIDER` y `LLM_MODEL` del entorno."""
        return cls()

    # ----------------------------------------------------------- delegados

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        return await self._client.generate(messages, config)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        async for fragmento in self._client.stream(messages, config):
            yield fragmento

    async def aclose(self) -> None:
        await self._client.aclose()

    def __repr__(self) -> str:  # pragma: no cover - ayuda de depuración
        return f"AsyncLLMManager(provider={self.provider!r}, model={self.model!r})"

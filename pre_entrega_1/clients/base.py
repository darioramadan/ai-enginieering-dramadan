"""Contrato común de los clientes LLM: asíncrono, con reintentos y errores controlados."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import AsyncIterator, Sequence

from schemas import ChatMessage, ModelConfig

DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY = 0.5


class LLMClientError(RuntimeError):
    """Error definitivo de un cliente LLM (ya agotados los reintentos)."""


class BaseLLMClient(ABC):
    """Base abstracta: define `generate`, `stream` y la política de reintentos.

    Las subclases solo implementan la llamada concreta al SDK
    (`_generate_once` / `_stream_once`) y declaran qué excepciones son
    reintentables (rate limit, red, timeout, error 5xx).
    """

    provider: str = "base"

    def __init__(
        self,
        model: str,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries no puede ser negativo")
        if base_delay < 0:
            raise ValueError("base_delay no puede ser negativo")
        self.model = model
        self.max_retries = max_retries
        self.base_delay = base_delay

    # ------------------------------------------------------------------ API

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        """Devuelve la respuesta completa como texto.

        Nunca propaga errores de red ni de rate limit: reintenta con backoff
        exponencial y, si se agotan los intentos, devuelve un mensaje
        controlado.
        """
        conversacion = self._validate_messages(messages)
        cfg = config or ModelConfig()

        for attempt in range(self.max_retries + 1):
            try:
                return await self._generate_once(conversacion, cfg)
            except self.retryable_exceptions as exc:
                if attempt >= self.max_retries:
                    return self._controlled_error(exc, attempt)
                await self._backoff(attempt)
            except Exception as exc:  # noqa: BLE001 - no rompemos el programa
                return self._controlled_error(exc, attempt, retryable=False)

        return self._controlled_error(None, self.max_retries)  # pragma: no cover

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Genera la respuesta token por token.

        Solo reintenta si el fallo ocurre antes del primer token, para no
        duplicar texto ya entregado.
        """
        conversacion = self._validate_messages(messages)
        cfg = config or ModelConfig()
        attempt = 0

        while True:
            ya_emitio = False
            try:
                async for fragmento in self._stream_once(conversacion, cfg):
                    ya_emitio = True
                    yield fragmento
                return
            except self.retryable_exceptions as exc:
                if ya_emitio or attempt >= self.max_retries:
                    yield self._controlled_error(exc, attempt)
                    return
                await self._backoff(attempt)
                attempt += 1
            except Exception as exc:  # noqa: BLE001
                yield self._controlled_error(exc, attempt, retryable=False)
                return

    # ------------------------------------------------------ a implementar

    @property
    @abstractmethod
    def retryable_exceptions(self) -> tuple[type[BaseException], ...]:
        """Excepciones del SDK que conviene reintentar."""

    @abstractmethod
    async def _generate_once(
        self, messages: Sequence[ChatMessage], config: ModelConfig
    ) -> str:
        """Una llamada concreta, sin reintentos."""

    @abstractmethod
    def _stream_once(
        self, messages: Sequence[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Un stream concreto, sin reintentos."""

    @abstractmethod
    async def aclose(self) -> None:
        """Cierra el cliente HTTP del SDK."""

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _validate_messages(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        """Acepta objetos o diccionarios y devuelve siempre objetos validados."""
        if not messages:
            raise ValueError("La conversación necesita al menos un mensaje")
        return [ChatMessage.model_validate(m) for m in messages]

    async def _backoff(self, attempt: int) -> None:
        """Espera exponencial no bloqueante (no usa `time.sleep`)."""
        delay = self.base_delay * (2**attempt)
        if delay:
            await asyncio.sleep(delay)

    def _controlled_error(
        self,
        exc: BaseException | None,
        attempts: int,
        *,
        retryable: bool = True,
    ) -> str:
        """Mensaje de error legible en lugar de una excepción sin control."""
        if exc is None:
            return f"[{self.provider}] No se pudo completar la solicitud."
        motivo = f"{type(exc).__name__}: {exc}".strip()
        if retryable:
            return (
                f"[{self.provider}] No se pudo completar la solicitud tras "
                f"{attempts + 1} intento(s). Motivo: {motivo}"
            )
        return f"[{self.provider}] Error no reintentable. Motivo: {motivo}"

    def __repr__(self) -> str:  # pragma: no cover - ayuda de depuración
        return f"{type(self).__name__}(model={self.model!r})"

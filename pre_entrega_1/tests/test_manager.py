import asyncio

import pytest

from clients.anthropic_client import AnthropicClient
from clients.openai_client import OpenAIClient
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


class FakeClient:
    """Cliente mínimo para verificar que el manager delega."""

    provider = "fake"

    def __init__(self):
        self.cerrado = False
        self.recibido = None

    async def generate(self, messages, config=None):
        self.recibido = (messages, config)
        return "respuesta fake"

    async def stream(self, messages, config=None):
        for fragmento in ["res", "puesta"]:
            yield fragmento

    async def aclose(self):
        self.cerrado = True


def test_lee_proveedor_desde_entorno(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    manager = AsyncLLMManager()
    assert manager.provider == "openai"
    assert isinstance(manager.client, OpenAIClient)
    assert manager.model == "gpt-4o-mini"


def test_lee_proveedor_anthropic(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
    manager = AsyncLLMManager()
    assert manager.provider == "anthropic"
    assert isinstance(manager.client, AnthropicClient)
    assert manager.model == "claude-3-5-haiku-latest"


def test_default_openai_sin_variable(monkeypatch):
    manager = AsyncLLMManager()
    assert manager.provider == "openai"


def test_modelo_por_variable_de_entorno(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    manager = AsyncLLMManager()
    assert manager.model == "gpt-4o"


def test_modelo_explicito_gana_al_entorno(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    assert AsyncLLMManager(model="gpt-4o-mini").model == "gpt-4o-mini"


def test_proveedor_invalido_lista_opciones():
    with pytest.raises(ValueError) as error:
        AsyncLLMManager(provider="gemini")
    mensaje = str(error.value)
    assert "gemini" in mensaje
    assert "openai" in mensaje and "anthropic" in mensaje


def test_from_env_construye_manager(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert AsyncLLMManager.from_env().provider == "anthropic"


def test_delega_generate_y_stream():
    manager = AsyncLLMManager(provider="openai")
    fake = FakeClient()
    manager._client = fake
    mensajes = [ChatMessage(role="user", content="hola")]
    config = ModelConfig()

    assert asyncio.run(manager.generate(mensajes, config)) == "respuesta fake"
    assert fake.recibido == (mensajes, config)

    async def recolectar():
        return [f async for f in manager.stream(mensajes, config)]

    assert asyncio.run(recolectar()) == ["res", "puesta"]


def test_acloss_delega_al_cliente():
    manager = AsyncLLMManager(provider="openai")
    fake = FakeClient()
    manager._client = fake
    asyncio.run(manager.aclose())
    assert fake.cerrado is True

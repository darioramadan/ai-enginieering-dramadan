import asyncio
from types import SimpleNamespace

import pytest

from clients.anthropic_client import AnthropicClient
from clients.openai_client import OpenAIClient
from schemas import ChatMessage, ModelConfig

MENSAJES = [ChatMessage(role="user", content="¿Qué es la entropía?")]
CONFIG = ModelConfig(temperature=0.5, max_tokens=64)


class ErrorTransitorio(Exception):
    """Simula un rate limit o un corte de red."""


def run(coro):
    return asyncio.run(coro)


async def recolectar(async_iterator):
    return [fragmento async for fragmento in async_iterator]


# ---------------------------------------------------------------- OpenAI


class _Delta(SimpleNamespace):
    pass


class _Choice(SimpleNamespace):
    pass


def _evento(texto):
    return SimpleNamespace(choices=[_Choice(delta=_Delta(content=texto))])


class FakeCompletions:
    def __init__(self, textos, fallos=0):
        self.textos = textos
        self.fallos = fallos
        self.llamadas = 0
        self.kwargs = []

    async def create(self, **kwargs):
        self.llamadas += 1
        self.kwargs.append(kwargs)
        if self.llamadas <= self.fallos:
            raise ErrorTransitorio(f"fallo {self.llamadas}")
        if kwargs.get("stream"):
            return self._stream()
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="".join(self.textos))
                )
            ]
        )

    async def _stream(self):
        for texto in self.textos:
            yield _evento(texto)


def fake_sdk(completions):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        close=_async_noop,
    )


async def _async_noop():
    return None


def hacer_cliente_openai(textos=("Hola",), fallos=0):
    cliente = OpenAIClient(api_key="sk-test-fake", base_delay=0)
    completions = FakeCompletions(list(textos), fallos=fallos)
    cliente._client = fake_sdk(completions)
    return cliente, completions


def test_openai_generate_devuelve_texto():
    cliente, completions = hacer_cliente_openai(("La entropía ", "es..."))
    assert run(cliente.generate(MENSAJES, CONFIG)) == "La entropía es..."
    kwargs = completions.kwargs[0]
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["temperature"] == 0.5
    assert kwargs["max_tokens"] == 64
    assert kwargs["messages"] == [{"role": "user", "content": "¿Qué es la entropía?"}]


def test_openai_stream_entrega_fragmentos():
    cliente, _ = hacer_cliente_openai(("La ", "entropía", " crece"))
    assert run(recolectar(cliente.stream(MENSAJES, CONFIG))) == [
        "La ",
        "entropía",
        " crece",
    ]


def test_openai_stream_ignora_fragmentos_vacios():
    cliente, completions = hacer_cliente_openai(("a", "", "b"))
    assert run(recolectar(cliente.stream(MENSAJES, CONFIG))) == ["a", "b"]


def test_openai_reintenta_rate_limit_y_luego_responde(monkeypatch):
    monkeypatch.setattr(
        OpenAIClient, "retryable_exceptions", property(lambda self: (ErrorTransitorio,))
    )
    cliente, completions = hacer_cliente_openai(("ok",), fallos=2)
    assert run(cliente.generate(MENSAJES, CONFIG)) == "ok"
    assert completions.llamadas == 3


def test_openai_devuelve_mensaje_controlado_si_se_agotan_reintentos(monkeypatch):
    monkeypatch.setattr(
        OpenAIClient, "retryable_exceptions", property(lambda self: (ErrorTransitorio,))
    )
    cliente, completions = hacer_cliente_openai(("ok",), fallos=99)
    salida = run(cliente.generate(MENSAJES, CONFIG))
    assert salida.startswith("[openai]")
    assert "4 intento(s)" in salida
    assert "ErrorTransitorio" in salida
    assert completions.llamadas == 4  # 1 llamada + 3 reintentos


def test_openai_stream_reintenta_si_falla_antes_del_primer_token(monkeypatch):
    monkeypatch.setattr(
        OpenAIClient, "retryable_exceptions", property(lambda self: (ErrorTransitorio,))
    )
    cliente, completions = hacer_cliente_openai(("hola",), fallos=1)
    assert run(recolectar(cliente.stream(MENSAJES, CONFIG))) == ["hola"]
    assert completions.llamadas == 2


def test_openai_error_no_reintentable_no_rompe(monkeypatch):
    class ErrorRaro(Exception):
        pass

    cliente, _ = hacer_cliente_openai()

    async def explota(**kwargs):
        raise ErrorRaro("boom")

    cliente._client.chat.completions.create = explota
    salida = run(cliente.generate(MENSAJES, CONFIG))
    assert salida.startswith("[openai]")
    assert "ErrorRaro" in salida


def test_validacion_de_mensajes_vacios():
    cliente, _ = hacer_cliente_openai()
    with pytest.raises(ValueError):
        run(cliente.generate([], CONFIG))


def test_acepta_diccionarios_ademas_de_modelos():
    cliente, _ = hacer_cliente_openai(("ok",))
    salida = run(
        cliente.generate([{"role": "user", "content": "hola"}], CONFIG)
    )
    assert salida == "ok"


# ------------------------------------------------------------- Anthropic


class FakeMessages:
    def __init__(self, textos, fallos=0):
        self.textos = textos
        self.fallos = fallos
        self.llamadas = 0
        self.kwargs = []

    async def create(self, **kwargs):
        self.llamadas += 1
        self.kwargs.append(kwargs)
        if self.llamadas <= self.fallos:
            raise ErrorTransitorio(f"fallo {self.llamadas}")
        contenido = [
            SimpleNamespace(type="text", text=t) for t in self.textos
        ]
        return SimpleNamespace(content=contenido)

    def stream(self, **kwargs):
        self.kwargs.append(kwargs)
        return _FakeStream(self.textos)


class _FakeStream:
    def __init__(self, textos):
        self._textos = textos

    async def __aenter__(self):
        return SimpleNamespace(text_stream=self._iterar())

    async def __aexit__(self, *args):
        return False

    async def _iterar(self):
        for texto in self._textos:
            yield texto


def hacer_cliente_anthropic(textos=("Hola",), fallos=0):
    cliente = AnthropicClient(api_key="sk-ant-test-fake", base_delay=0)
    mensajes = FakeMessages(list(textos), fallos=fallos)
    cliente._client = SimpleNamespace(messages=mensajes, close=_async_noop)
    return cliente, mensajes


def test_anthropic_generate_concatena_bloques():
    cliente, mensajes = hacer_cliente_anthropic(("La entropía ", "crece."))
    assert run(cliente.generate(MENSAJES, CONFIG)) == "La entropía crece."
    kwargs = mensajes.kwargs[0]
    assert kwargs["model"] == "claude-3-5-haiku-latest"
    assert kwargs["messages"] == [{"role": "user", "content": "¿Qué es la entropía?"}]
    assert "system" not in kwargs


def test_anthropic_extrae_system_y_no_lo_manda_como_mensaje():
    cliente, mensajes = hacer_cliente_anthropic(("ok",))
    conversacion = [
        ChatMessage(role="system", content="Sos un profesor."),
        ChatMessage(role="user", content="hola"),
    ]
    run(cliente.generate(conversacion, CONFIG))
    kwargs = mensajes.kwargs[0]
    assert kwargs["system"] == "Sos un profesor."
    assert kwargs["messages"] == [{"role": "user", "content": "hola"}]


def test_anthropic_stream_entrega_fragmentos():
    cliente, _ = hacer_cliente_anthropic(("La ", "entropía"))
    assert run(recolectar(cliente.stream(MENSAJES, CONFIG))) == ["La ", "entropía"]


def test_anthropic_reintenta_antes_del_primer_token(monkeypatch):
    monkeypatch.setattr(
        AnthropicClient,
        "retryable_exceptions",
        property(lambda self: (ErrorTransitorio,)),
    )
    cliente, mensajes = hacer_cliente_anthropic(("hola",), fallos=1)
    assert run(cliente.generate(MENSAJES, CONFIG)) == "hola"
    assert mensajes.llamadas == 2


def test_anthropic_mensaje_controlado_al_agotar_reintentos(monkeypatch):
    monkeypatch.setattr(
        AnthropicClient,
        "retryable_exceptions",
        property(lambda self: (ErrorTransitorio,)),
    )
    cliente, _ = hacer_cliente_anthropic(("hola",), fallos=99)
    salida = run(cliente.generate(MENSAJES, CONFIG))
    assert salida.startswith("[anthropic]")
    assert "4 intento(s)" in salida

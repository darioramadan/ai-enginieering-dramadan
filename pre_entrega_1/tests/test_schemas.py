import pytest
from pydantic import ValidationError

from schemas import ChatMessage, ModelConfig


def test_chat_message_valido_limpia_espacios():
    mensaje = ChatMessage(role="user", content="  ¿Qué es la entropía?  ")
    assert mensaje.content == "¿Qué es la entropía?"


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_chat_message_acepta_roles_validos(role):
    assert ChatMessage(role=role, content="hola").role == role


def test_chat_message_rechaza_rol_invalido():
    with pytest.raises(ValidationError):
        ChatMessage(role="robot", content="hola")


@pytest.mark.parametrize("contenido", ["", "   "])
def test_chat_message_rechaza_contenido_vacio(contenido):
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content=contenido)


def test_chat_message_rechaza_campos_extra():
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="hola", extra="no")


def test_chat_message_requiere_campos():
    with pytest.raises(ValidationError):
        ChatMessage(role="user")


def test_model_config_defaults():
    config = ModelConfig()
    assert 0 <= config.temperature <= 2
    assert config.max_tokens > 0


@pytest.mark.parametrize("temperatura", [0, 0.7, 2])
def test_model_config_temperatura_en_rango(temperatura):
    assert ModelConfig(temperature=temperatura).temperature == temperatura


@pytest.mark.parametrize("temperatura", [-0.1, 2.1, 10])
def test_model_config_rechaza_temperatura_fuera_de_rango(temperatura):
    with pytest.raises(ValidationError):
        ModelConfig(temperature=temperatura)


@pytest.mark.parametrize("max_tokens", [0, -5])
def test_model_config_rechaza_max_tokens_invalido(max_tokens):
    with pytest.raises(ValidationError):
        ModelConfig(max_tokens=max_tokens)


def test_model_config_acepta_max_tokens_positivo():
    assert ModelConfig(max_tokens=1).max_tokens == 1

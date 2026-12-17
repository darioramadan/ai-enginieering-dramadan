"""Configuración compartida por los clientes y el pipeline de LangChain."""
import os

DEFAULT_PROVIDER = "openai"
DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-3-5-haiku-latest"}


def seleccionar_proveedor(provider=None, model=None):
    elegido = (provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if elegido not in DEFAULT_MODELS:
        raise ValueError(f"Proveedor no soportado: {elegido!r}. Opciones válidas: {', '.join(sorted(DEFAULT_MODELS))}.")
    return elegido, model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[elegido]

"""Demo de la Pre-entrega 1: misma pregunta en modo normal y streaming.

Uso:
    cp .env.example .env   # completá la API key del proveedor elegido
    python main.py
"""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

PREGUNTA = "¿Qué es la entropía?"


async def main() -> None:
    load_dotenv()

    mensajes = [
        ChatMessage(
            role="system",
            content="Sos un profesor de física claro, breve y preciso.",
        ),
        ChatMessage(role="user", content=PREGUNTA),
    ]
    config = ModelConfig(temperature=0.7, max_tokens=300)

    manager = AsyncLLMManager.from_env()
    print(f"Proveedor: {manager.provider} | Modelo: {manager.model}")
    print(f"Pregunta: {PREGUNTA}\n")

    try:
        print("=== 1) Respuesta completa ===")
        respuesta = await manager.generate(mensajes, config)
        print(respuesta)

        print("\n=== 2) Streaming token por token ===")
        async for fragmento in manager.stream(mensajes, config):
            print(fragmento, end="", flush=True)
        print()
    finally:
        await manager.aclose()


if __name__ == "__main__":
    asyncio.run(main())

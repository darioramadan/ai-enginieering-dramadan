# Unified Async LLM Client — Pre-entrega 1 (AI Engineering, Coderhouse)

Cliente único para conversar con **OpenAI** o **Anthropic** desde el mismo código, con
streaming asíncrono real, validación de datos con Pydantic y reintentos ante rate limit
o fallas de red.

> Comisión `#102140` · Módulo 1 · Python 3.12

---

## Estructura

```
.
├── clients/
│   ├── __init__.py
│   ├── base.py              # BaseLLMClient: contrato + reintentos + errores controlados
│   ├── openai_client.py     # OpenAIClient  (AsyncOpenAI)
│   └── anthropic_client.py  # AnthropicClient (AsyncAnthropic)
├── schemas.py               # ChatMessage y ModelConfig (Pydantic)
├── manager.py               # AsyncLLMManager: elige proveedor según LLM_PROVIDER
├── main.py                  # Demo: "¿Qué es la entropía?" normal + streaming
├── tests/                   # 42 tests, corren sin API keys ni red
├── .env.example
├── requirements.txt
└── README.md
```

## Diagrama de flujo

```
                 .env (LLM_PROVIDER)
                          │
                          ▼
                 AsyncLLMManager ──► OpenAIClient   ─┐
                          │                          ├─► BaseLLMClient
                          └────────► AnthropicClient ┘        │
                                                              ├─ generate() -> str
                                                              └─ stream()   -> async yield
```

## Requisitos

- Python 3.12
- Una API key de OpenAI **o** de Anthropic (solo una hace falta)
- Dependencias: `openai`, `anthropic`, `pydantic`, `python-dotenv`

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # completar la key del proveedor elegido
```

## Variables de entorno

| Variable | Obligatoria | Descripción |
|---|---|---|
| `LLM_PROVIDER` | No (default `openai`) | `openai` o `anthropic` |
| `LLM_MODEL` | No | Modelo a usar; si falta se usa el default del proveedor |
| `OPENAI_API_KEY` | Si `LLM_PROVIDER=openai` | Key de OpenAI |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic` | Key de Anthropic |

El archivo `.env` está en `.gitignore`: nunca se sube al repositorio.

## Ejecutar

```bash
python main.py
```

Salida esperada: la misma pregunta (`"¿Qué es la entropía?"`) una vez completa y otra
en streaming, token por token.

## Tests

```bash
pytest -q
```

Los tests usan dobles de prueba del SDK, así que **no consumen tokens ni necesitan
API keys**: validan esquemas, selección de proveedor, streaming, reintentos y errores
controlados.

## Decisiones de diseño

- **Un solo contrato:** `BaseLLMClient` define `generate()` y `stream()`; los dos
  clientes solo implementan la llamada concreta al SDK.
- **Validación temprana:** `ChatMessage` y `ModelConfig` validan rol, contenido no
  vacío, temperatura entre 0 y 2 y `max_tokens > 0` antes de tocar la red.
- **Streaming real:** `stream()` es un generador asíncrono (`yield` dentro de
  `async for`) que recorre el stream del SDK, sin bloquear el event loop.
- **Reintentos con backoff exponencial:** `asyncio.sleep`, nunca `time.sleep`.
  El stream solo reintenta si el fallo ocurre antes del primer token, para no
  duplicar texto ya entregado.
- **Errores controlados:** al agotar los intentos se devuelve un texto
  `[proveedor] No se pudo completar la solicitud...` en lugar de una excepción que
  corte el programa.
- **Diferencia entre SDKs:** Anthropic no acepta `system` en la lista de mensajes,
  así que `AnthropicClient` lo extrae y lo envía en el parámetro `system`.

## Checklist contra la rúbrica

| Criterio | Peso | Dónde está |
|---|---|---|
| Abstracción de proveedores (`BaseLLMClient` + `AsyncLLMManager`) | 35 % | `clients/base.py`, `manager.py` |
| Implementación de Streaming Asíncrono | 25 % | `clients/openai_client.py`, `clients/anthropic_client.py`, `schemas` no aplica |
| Validación de Esquemas con Pydantic | 20 % | `schemas.py` |
| Resiliencia y Manejo de Errores | 20 % | `clients/base.py` (`generate`/`stream`), backoff y mensajes controlados |

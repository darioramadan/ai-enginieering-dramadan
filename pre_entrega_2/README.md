# Pipeline de extracción técnica — Pre-entrega 2

Pipeline asíncrono que recibe un texto y devuelve un objeto Pydantic con tecnologías, criticidad y resumen técnico. La selección de proveedor y modelo se reutiliza desde `pre_entrega_1/provider_config.py`, también utilizado por el manager de la primera entrega. LangChain utiliza sus propias integraciones de chat para soportar salida estructurada; no se invoca directamente el manager anterior porque su interfaz devuelve texto y no conserva los metadatos requeridos de salida estructurada.

## Instalación

Python 3.12 o superior. Crear entorno virtual, activarlo e instalar `pip install -r requirements.txt`. En Windows: `.venv\Scripts\activate`; en Unix: `source .venv/bin/activate`. Copiar `.env.example` a `.env` solo para ejecución real y configurar el proveedor y su clave. No subir `.env` al repositorio.

## Ejecución y pruebas

- `python main.py`: demostración asíncrona **sin red**, con un modelo doble determinista. La respuesta de la demo está predeterminada y no representa una extracción por IA.
- `python -m pytest -q`: pruebas sin claves ni llamadas a servicios pagos. Verificado localmente: **12 passed**.
- `python main.py --live`: llamada real al proveedor configurado. **Puede generar cargos**; usar solo con autorización y credenciales propias. No fue probada contra APIs reales.

La demo devuelve por ejemplo:

```json
{
  "tecnologias": ["Redis"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "Redis no responde a las solicitudes."
}
```

Si no hay tecnologías identificables, el contrato exige una lista no vacía: el procesamiento falla tras los reintentos en lugar de inventarlas.

## Diseño y límites

`ChatPromptTemplate` recibe el texto y las instrucciones de formato; se compone con `model.with_structured_output(ExtraccionTecnica, include_raw=True)` usando LCEL. Se comprueba `finish_reason`/`stop_reason` para detectar truncamiento y se valida el objeto; `.with_retry()` reintenta ante salida inválida o truncada.

### Configuración por variables de entorno

| Variable | Valor por defecto | Uso |
|---|---|---|
| `LLM_PROVIDER` | `openai` | Proveedor (`openai` o `anthropic`), leído vía `pre_entrega_1/provider_config.py` |
| `LLM_MODEL` | según proveedor | Modelo a usar (por defecto `gpt-4o-mini` o `claude-3-5-haiku-latest`) |
| `MAX_INTENTOS` | `2` | Total de intentos de `.ainvoke()` ante respuesta inválida o truncada (entero ≥ 1) |
| `MAX_CARACTERES_ENTRADA` | `12000` | Tope conservador de caracteres para el texto de entrada (entero ≥ 1) |

- **Duración:** `process_text` mide cada `.ainvoke()` con `time.perf_counter()` y registra en los logs `Extracción completada en X.XXX s`; si falla, `La invocación falló tras X.XXX s`. Los logs no incluyen el texto ni claves.
- **Contexto:** antes de llamar al modelo se rechaza un texto que supere `MAX_CARACTERES_ENTRADA` con `TextoDemasiadoLargo`, sin consumir tokens. El valor por defecto deja margen amplio para la ventana de contexto de los modelos sugeridos; si se necesita un texto más largo, conviene dividirlo o aumentarlo solo con un modelo que soporte más contexto.
- **Reintentos:** `MAX_INTENTOS` calibra `stop_after_attempt` de `.with_retry()`; valores inválidos fallan temprano con un mensaje claro. Tras agotar los intentos se devuelve una excepción controlada (`RespuestaInvalida`), no una respuesta inventada.
- **Errores de red o autenticación:** no se reintentan en este pipeline; se propagan y se registra la duración hasta la falla.

## Rúbrica

- Pydantic y salida estructurada (30 %): `schemas.py`, `chain.py`.
- LCEL y prompt (30 %): `construir_cadena`.
- Asincronía y resiliencia (25 %): `process_text`, `ainvoke`, validación y reintento.
- Repositorio y script (15 %): módulos, `main.py` y pruebas.

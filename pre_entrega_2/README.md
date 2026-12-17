# Pipeline de extracción técnica — Pre-entrega 2

Pipeline asíncrono que recibe un texto y devuelve un objeto Pydantic con tecnologías, criticidad y resumen técnico. La selección de proveedor y modelo se reutiliza desde `pre_entrega_1/provider_config.py`, también utilizado por el manager de la primera entrega. LangChain utiliza sus propias integraciones de chat para soportar salida estructurada; no se invoca directamente el manager anterior porque su interfaz devuelve texto y no conserva los metadatos requeridos de salida estructurada.

## Instalación

Python 3.12 o superior. Crear entorno virtual, activarlo e instalar `pip install -r requirements.txt`. En Windows: `.venv\Scripts\activate`; en Unix: `source .venv/bin/activate`. Copiar `.env.example` a `.env` solo para ejecución real y configurar el proveedor y su clave. No subir `.env` al repositorio.

## Ejecución y pruebas

- `python main.py`: demostración asíncrona **sin red**, con un modelo doble determinista. La respuesta de la demo está predeterminada y no representa una extracción por IA.
- `python -m pytest -q`: pruebas sin claves ni llamadas a servicios pagos.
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

`ChatPromptTemplate` recibe el texto y las instrucciones de formato; se compone con `model.with_structured_output(ExtraccionTecnica, include_raw=True)` usando LCEL. Se comprueba `finish_reason`/`stop_reason` para detectar truncamiento y se valida el objeto; `.with_retry()` permite dos intentos ante salida inválida o truncada. Los logs señalan validaciones y fallas sin registrar el texto ni claves. Errores de red o autenticación no se reintentan en este pipeline; se propagan. Tras dos respuestas inválidas se devuelve una excepción controlada, no una respuesta inventada.

## Rúbrica

- Pydantic y salida estructurada (30 %): `schemas.py`, `chain.py`.
- LCEL y prompt (30 %): `construir_cadena`.
- Asincronía y resiliencia (25 %): `process_text`, `ainvoke`, validación y reintento.
- Repositorio y script (15 %): módulos, `main.py` y pruebas.

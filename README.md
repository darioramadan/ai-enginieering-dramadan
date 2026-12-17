# AI Engineering — proyecto acumulativo

Repositorio de pre-entregas del curso AI Engineering, comisión 102140.

- [Pre-entrega 1 — Cliente asíncrono de LLM](pre_entrega_1/README.md): abstracción de proveedores, streaming y validación.
- [Pre-entrega 2 — Pipeline validado](pre_entrega_2/README.md): extracción técnica con LangChain, Pydantic y reintentos.

La segunda entrega utiliza la configuración de proveedor compartida con el cliente de la primera (`pre_entrega_1/provider_config.py`). Las integraciones de LangChain aportan salida estructurada y metadatos necesarios para el pipeline. El repositorio original de la primera entrega permanece separado y sin modificar.

Cada carpeta incluye instrucciones y pruebas. Las demostraciones y pruebas locales de la segunda entrega usan un modelo simulado sin red; una llamada real a proveedores puede tener costo y requiere autorización y credenciales.

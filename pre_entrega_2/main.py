"""Ejemplo asíncrono sin red por defecto; --live usa un servicio externo de pago."""
import argparse
import asyncio
import logging

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from chain import construir_cadena, process_text
from schemas import ExtraccionTecnica


class ModeloDemo:
    """Doble determinista para comprobar la integración sin consumir una API."""
    def with_structured_output(self, schema, include_raw):
        def responder(_):
            return {"raw": AIMessage(content="", response_metadata={"finish_reason": "stop"}),
                    "parsed": schema(tecnologias=["Redis"], nivel_de_criticidad="alta",
                                     resumen_tecnico="Redis no responde a las solicitudes."),
                    "parsing_error": None}
        return RunnableLambda(responder)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true', help='Llamar al proveedor configurado; puede generar cargos')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    cadena = None if args.live else construir_cadena(ModeloDemo())
    resultado = await process_text('El servidor Redis dejó de responder a todas las solicitudes.', cadena=cadena)
    print(resultado.model_dump_json(indent=2))


if __name__ == '__main__':
    asyncio.run(main())

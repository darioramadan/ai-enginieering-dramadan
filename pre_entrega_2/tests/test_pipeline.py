import pytest
from pydantic import ValidationError

from schemas import ExtraccionTecnica


from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from chain import construir_cadena, process_text


class ModeloFalso:
    def __init__(self, respuestas):
        self.respuestas = iter(respuestas)
        self.intentos = 0

    def with_structured_output(self, schema, include_raw):
        assert schema is ExtraccionTecnica and include_raw
        def responder(_):
            self.intentos += 1
            return next(self.respuestas)
        return RunnableLambda(responder)


@pytest.mark.asyncio
async def test_reintenta_respuesta_incompleta():
    valido = ExtraccionTecnica(tecnologias=['Redis'], nivel_de_criticidad='alta', resumen_tecnico='Redis falló')
    modelo = ModeloFalso([
        {'raw': AIMessage(content='', response_metadata={'finish_reason': 'length'}), 'parsed': None, 'parsing_error': None},
        {'raw': AIMessage(content='', response_metadata={'finish_reason': 'stop'}), 'parsed': valido, 'parsing_error': None},
    ])
    assert await process_text('Redis falla', cadena=construir_cadena(modelo)) == valido
    assert modelo.intentos == 2


@pytest.mark.asyncio
async def test_reintenta_error_de_parseo():
    valido = ExtraccionTecnica(tecnologias=['Python'], nivel_de_criticidad='media', resumen_tecnico='Error')
    modelo = ModeloFalso([
        {'raw': AIMessage(content=''), 'parsed': None, 'parsing_error': ValueError('JSON')},
        {'raw': AIMessage(content=''), 'parsed': valido, 'parsing_error': None},
    ])
    assert await process_text('Python falla', cadena=construir_cadena(modelo)) == valido
    assert modelo.intentos == 2


@pytest.mark.asyncio
async def test_agota_reintentos():
    from chain import RespuestaInvalida
    respuesta = {'raw': AIMessage(content=''), 'parsed': None, 'parsing_error': ValueError('incompleto')}
    modelo = ModeloFalso([respuesta, respuesta])
    with pytest.raises(RespuestaInvalida):
        await process_text('Texto ambiguo', cadena=construir_cadena(modelo))
    assert modelo.intentos == 2


@pytest.mark.asyncio
async def test_rechaza_entrada_vacia():
    with pytest.raises(ValueError):
        await process_text('  ')


@pytest.mark.parametrize('proveedor,clave', [('openai', 'OPENAI_API_KEY'), ('anthropic', 'ANTHROPIC_API_KEY')])
def test_configuracion_proveedor_sin_red(monkeypatch, proveedor, clave):
    from chain import crear_modelo
    monkeypatch.setenv('LLM_PROVIDER', proveedor)
    monkeypatch.setenv(clave, 'clave-falsa-para-test')
    monkeypatch.delenv('LLM_MODEL', raising=False)
    cadena = construir_cadena(crear_modelo())
    assert cadena is not None


def test_esquema_rechaza_campos_incompletos():
    with pytest.raises(ValidationError):
        ExtraccionTecnica.model_validate({"tecnologias": [], "nivel_de_criticidad": "alta"})

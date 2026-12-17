"""Contrato de salida para la extracción de entidades técnicas."""
from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Criticidad(str, Enum):
    baja = "baja"
    media = "media"
    alta = "alta"


class ExtraccionTecnica(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    tecnologias: list[str] = Field(min_length=1, description="Tecnologías identificadas explícitamente")
    nivel_de_criticidad: Criticidad
    resumen_tecnico: str = Field(min_length=1)

    @field_validator("tecnologias")
    @classmethod
    def validar_tecnologias(cls, valores: list[str]) -> list[str]:
        if any(not valor.strip() for valor in valores):
            raise ValueError("Las tecnologías no pueden estar vacías")
        return [valor.strip() for valor in valores]

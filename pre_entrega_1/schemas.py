"""Esquemas Pydantic compartidos por todos los clientes LLM.

La validación vive en un único lugar: cualquier cliente recibe objetos ya
validados, así que los rangos de temperatura y de tokens no se repiten.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Un turno de la conversación."""

    model_config = ConfigDict(extra="forbid")

    role: Role = Field(..., description="Quién habla: system, user o assistant.")
    content: str = Field(..., description="Texto del mensaje. No puede estar vacío.")

    @field_validator("content")
    @classmethod
    def _content_no_vacio(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("content no puede estar vacío")
        return value


class ModelConfig(BaseModel):
    """Parámetros de generación validados por rango."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Creatividad del modelo, entre 0 y 2.",
    )
    max_tokens: int = Field(
        default=1024,
        gt=0,
        description="Máximo de tokens a generar, mayor que 0.",
    )

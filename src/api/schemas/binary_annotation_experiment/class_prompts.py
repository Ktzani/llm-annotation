from typing import List, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from src.systems.llm_annotation_system.core.binary_response_processor import BinaryResponseProcessor


class BinaryExample(BaseModel):
    """
    Labeled example of a class prompt.
    """

    text: str = Field(
        ...,
        description="Texto do exemplo."
    )

    answer: str = Field(
        ...,
        description="Se o texto pertence à classe: \"yes\"/\"no\" (aceita também \"sim\"/\"não\"). Entra no prompt como escrito."
    )

    @field_validator("answer")
    @classmethod
    def _validate_answer(cls, value: str) -> str:
        """The example answer must be yes/no"""
        if BinaryResponseProcessor.parse_answer(value) == -1:
            raise ValueError(f"answer '{value}' inválido (use \"yes\"/\"no\" ou \"sim\"/\"não\")")
        return value.strip()


class ClassPrompt(BaseModel):
    """
    Prompt of one class in the binary annotation.

    Two forms:
    - `prompt`: full class prompt (needs the {text} placeholder); or
    - `description` (+ `examples`): go into the default template (BINARY_CLASS_PROMPT or custom_prompt).
    Each example is free text (a situation that illustrates the class) or {"text", "answer"}.
    """

    prompt: Optional[str] = Field(
        default=None,
        description="Prompt completo da classe, com {text} onde entra o texto. Se definido, ignora description/examples."
    )

    description: Optional[str] = Field(
        default=None,
        description="Descrição da classe, renderizada no {class_description} do template."
    )

    examples: List[Union[str, BinaryExample]] = Field(
        default_factory=list,
        description=(
            "Exemplos da classe, um por linha no {examples} do template: texto livre vira '- <texto>' e "
            "{\"text\", \"answer\"} vira '- Mensagem: <text> → Resposta: <answer>'."
        )
    )

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value):
        """Accepts the full prompt directly as a string instead of the object"""
        return {"prompt": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def _validate_prompt(self) -> "ClassPrompt":
        """Requires the full prompt (with {text}) or the class description"""
        if self.prompt:
            if "{text}" not in self.prompt:
                raise ValueError("o prompt da classe precisa do marcador {text}")
        elif not self.description:
            raise ValueError("informe 'prompt' (completo) ou 'description' (+ 'examples') da classe")
        return self

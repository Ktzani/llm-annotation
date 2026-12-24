from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.config.instance_selection import DEFAULT_IS_METHOD, INSTANCE_SELECTION_STRATEGIES


def _default_is_params() -> Dict[str, Any]:
    """Default parameters of the default IS method (biO-IS), from the central config."""
    params = dict(INSTANCE_SELECTION_STRATEGIES[DEFAULT_IS_METHOD])
    params.pop("description", None)
    return params


class FineTuningInstanceSelectionSweep(BaseModel):
    """IS curve: one fine-tuning per value of `param`, with the other `params` fixed."""

    param: str = Field(default="beta", description="Parâmetro do método variado na curva (ex.: 'beta').")
    values: List[float] = Field(..., min_length=1, description="Valores de `param`, um fine-tuning por valor.")


class FineTuningInstanceSelectionConfig(BaseModel):
    """
    Configuration of the instance selection filtering applied to the annotated
    set before fine-tuning.

    `params` carries the chosen method's own parameters — so new filtering
    methods can be added without changing this schema. The
    default reflects the default method (biO-IS) and its parameters
    (`{"beta": 0.25, "theta": 0.5}`), defined in
    `src/config/instance_selection.py`.
    """

    # Example shown in Swagger/OpenAPI (avoids the generic placeholder
    # `additionalProp1` that Swagger shows for Dict[str, Any]).
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "enabled": True,
                "method": "bio-is",
                "params": {"beta": 0.25, "theta": 0.5},
                "sweep": None,
            }
        }
    )

    enabled: bool = Field(
        default=True,
        description="Se True, filtra instâncias redundantes/ruidosas antes do fine-tuning",
    )
    method: str = Field(
        default=DEFAULT_IS_METHOD,
        description="Método de seleção de instâncias (ex.: 'bio-is')",
    )
    params: Dict[str, Any] = Field(
        default_factory=_default_is_params,
        examples=[{"beta": 0.25, "theta": 0.5}],
        description=(
            "Parâmetros específicos do método selecionado "
            "(biO-IS: {'beta': 0.25, 'theta': 0.5})."
        ),
    )
    sweep: Optional[FineTuningInstanceSelectionSweep] = Field(
        default=None,
        description=(
            "Curva de IS: treina um modelo por valor de `sweep.param` (ex.: beta) com os demais `params` "
            "fixos e salva retenção × macro-F1 em `curve.csv`. Vazio: um único fine-tuning com `params`."
        ),
    )

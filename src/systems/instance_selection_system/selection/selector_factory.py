"""
Factory of instance selectors.

Mirrors ``get_selector`` from the bio-is repository. New methods (CNN, ENN,
DROP3, e2sc, ...) can be registered here without changing the rest of the pipeline.
"""
from src.config.instance_selection import INSTANCE_SELECTION_STRATEGIES, RANDOM_STATE
from src.systems.instance_selection_system.selection.biois import BIOIS


def get_selector(method: str, random_state: int = RANDOM_STATE, **overrides):
    """
    Returns a configured instance selector.

    Parameters
    ----------
    method : str
        Method name (e.g. ``"bio-is"``).
    random_state : int
        Seed for reproducibility.
    **overrides
        Overrides the method's default hyperparameters (e.g. ``beta=0.3``).
    """
    if method not in INSTANCE_SELECTION_STRATEGIES:
        raise ValueError(
            f"Método de seleção desconhecido: '{method}'. "
            f"Disponíveis: {list(INSTANCE_SELECTION_STRATEGIES.keys())}"
        )

    params = {**INSTANCE_SELECTION_STRATEGIES[method], **overrides}

    if method == "bio-is":
        return BIOIS(
            beta=params["beta"],
            theta=params["theta"],
            random_state=random_state,
        )

    raise ValueError(f"Método '{method}' registrado mas não implementado.")

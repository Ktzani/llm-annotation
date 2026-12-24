"""
Stopping Status - Estimate file convention and reading of the stopping status
"""
from pathlib import Path
from typing import List

import pandas as pd
from loguru import logger


class StoppingStatusReader:
    """
    Reads which groups have already met the stopping criterion.

    Responsibilities:
    - Centralize where the estimate of each round is saved
    - Tell the draw which groups have status `parar` in the estimate of the last round
    - Refuse the decision if the estimate still has pending documents (incomplete round)
    """

    OUTPUT_SUBDIR = "estimativas"
    SUMMARY_PATTERN = "estimativa_ate_rodada_{:02d}.csv"
    STOP = "parar"

    def __init__(self):
        logger.debug("StoppingStatusReader inicializado")

    @classmethod
    def summary_path(cls, validation_dir: Path, n_rounds: int) -> Path:
        return Path(validation_dir) / cls.OUTPUT_SUBDIR / cls.SUMMARY_PATTERN.format(n_rounds)

    def stopped_groups(self, validation_dir: Path, n_rounds: int) -> List[str]:
        """Groups with status `parar` on the main metric after `n_rounds` rounds."""
        path = self.summary_path(validation_dir, n_rounds)
        if not path.exists():
            raise FileNotFoundError(
                f"Estimativa da rodada {n_rounds} não encontrada ({path}). Rode "
                f"run_human_validation.py (mode=\"estimativa\") com as planilhas preenchidas antes de pedir a próxima rodada."
            )
        summary = pd.read_csv(path)
        primary = summary[summary["principal"]]
        pending = int((primary["n_entregues"] - primary["n_completos"]).sum())
        if pending:
            raise ValueError(
                f"A estimativa da rodada {n_rounds} tem {pending} documento(s) sem resposta de todos os "
                f"avaliadores. Aguarde as planilhas completas e recalcule antes de pedir a próxima rodada."
            )
        return sorted(primary.loc[primary["status"] == self.STOP, "grupo"].tolist())

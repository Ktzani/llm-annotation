"""Second Label Budget - Cobertura do rótulo do benchmark quando um segundo rótulo é oferecido numa fração fixa dos registros de teste (artigo, Apêndice F)"""

import re
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from src.systems.fine_tune_system.evaluation.regime_comparison import RegimeComparison
from src.systems.fine_tune_system.training.calibration import PREDICTIONS_FILE


class SecondLabelBudget:
    """
    Oferece a segunda escolha do estudante nos registros de teste em que ela é mais provável
    Responsabilidades: ordenar os registros de cada fold pela probabilidade da segunda escolha, oferecer dois rótulos nos primeiros ⌊budget·n⌋ e contar as listas que contêm o rótulo do benchmark
    """

    FOLD_PATTERN = re.compile(r"fold_(\d+)")

    def __init__(self, comparison: RegimeComparison, budget: float = 0.10):
        self.comparison = comparison
        self.budget = budget

    def fold_metrics(self, predictions: pd.DataFrame) -> Dict[str, float]:
        """never (acurácia top-1), at_budget (cobertura com o orçamento), gain (a diferença entre os dois) e cutoff_tie (1 se o corte separa um empate)"""
        probs = predictions.filter(like="prob_").to_numpy()
        y = predictions["label"].to_numpy()
        order = np.argsort(-probs, axis=1)
        first, second = order[:, 0], order[:, 1]
        p_second = probs[np.arange(len(y)), second]
        k = int(np.floor(self.budget * len(y)))
        ranked = np.argsort(-p_second, kind="stable")
        offered = np.zeros(len(y), dtype=bool)
        offered[ranked[:k]] = True
        never = float((first == y).mean())
        at_budget = float(((first == y) | (offered & (second == y))).mean())
        tie = 0 < k < len(y) and p_second[ranked[k - 1]] == p_second[ranked[k]]
        return {"never": never, "at_budget": at_budget, "gain": at_budget - never, "cutoff_tie": float(tie)}

    def load_folds(self, dataset: str, regimes: Iterable[str]) -> pd.DataFrame:
        """Formato longo (dataset, system, metric, fold, value) sobre todos os registros de teste de cada fold"""
        runs = self.comparison.locate_runs(dataset)
        rows = []
        for regime in regimes:
            for path in sorted(Path(runs[regime]).rglob(PREDICTIONS_FILE)):
                fold = int(self.FOLD_PATTERN.search(str(path)).group(1))
                for metric, value in self.fold_metrics(pd.read_csv(path)).items():
                    rows.append({"dataset": dataset, "system": regime, "metric": metric, "fold": fold, "value": value})
        return pd.DataFrame(rows)

"""Second Label Budget - Benchmark-label coverage when a second label is offered on a fixed share of the test records (paper, Appendix F)"""

import re
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from src.systems.fine_tune_system.evaluation.regime_comparison import RegimeComparison
from src.systems.fine_tune_system.training.calibration import PREDICTIONS_FILE


class SecondLabelBudget:
    """
    Offers the student's second choice on the test records where that choice is most probable
    Responsibilities: rank each fold's records by the second-choice probability, offer two labels on the first ⌊budget·n⌋ and count lists with the benchmark label
    """

    FOLD_PATTERN = re.compile(r"fold_(\d+)")

    def __init__(self, comparison: RegimeComparison, budget: float = 0.10):
        self.comparison = comparison
        self.budget = budget

    def fold_metrics(self, predictions: pd.DataFrame) -> Dict[str, float]:
        """never (top-1 accuracy), at_budget (coverage with the budget), gain (their difference) and cutoff_tie (1 if the cutoff splits a tie)"""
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
        """Long format (dataset, system, metric, fold, value) over all test records of each fold"""
        runs = self.comparison.locate_runs(dataset)
        rows = []
        for regime in regimes:
            for path in sorted(Path(runs[regime]).rglob(PREDICTIONS_FILE)):
                fold = int(self.FOLD_PATTERN.search(str(path)).group(1))
                for metric, value in self.fold_metrics(pd.read_csv(path)).items():
                    rows.append({"dataset": dataset, "system": regime, "metric": metric, "fold": fold, "value": value})
        return pd.DataFrame(rows)

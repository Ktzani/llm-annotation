"""Disagreement Structure - Measures whether each regime's classifier reproduces the LLM disagreement on the 2x1 test texts (RQ6)"""

import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from loguru import logger

from src.systems.fine_tune_system.evaluation.regime_comparison import RegimeComparison
from src.systems.fine_tune_system.training.calibration import PREDICTIONS_FILE
from src.utils.get_text_id_from_text import get_text_id_from_text


class DisagreementStructure:
    """
    Per-fold metrics, in long format, over each regime's test probabilities
    Responsibilities: map text_id → (majority class, minority class, stratum) from the consensus and measure top-2, confidence and mass on the minority LLM's class
    """

    VOTE_COLUMN = re.compile(r".+_consensus$")
    FOLD_PATTERN = re.compile(r"fold_(\d+)")

    def __init__(self, comparison: RegimeComparison):
        self.comparison = comparison

    def votes(self, dataset: str) -> pd.DataFrame:
        """text_id → majority, minority and dissenter (2x1 only; LLM of the minority vote) and stratum (3x0, 2x1, 1x1x1 or voto_invalido)"""
        consensus = pd.read_csv(self.comparison.annotation_dir(dataset) / "consensus" / "dataset_consenso.csv")
        vote_cols = [c for c in consensus.columns if self.VOTE_COLUMN.match(c)]
        votes = consensus[vote_cols].to_numpy()
        majority = consensus["resolved_annotation"].to_numpy()

        stratum = consensus["most_common_count"].map({3: "3x0", 2: "2x1"}).fillna("1x1x1").to_numpy()
        stratum = np.where((votes == -1).any(axis=1), "voto_invalido", stratum)
        minority = [
            next(v for v in row if v != m) if s == "2x1" else -1
            for row, m, s in zip(votes, majority, stratum)
        ]
        dissenter = [
            vote_cols[list(row).index(m)].removesuffix("_consensus") if s == "2x1" else None
            for row, m, s in zip(votes, minority, stratum)
        ]
        text_id = consensus["text"].astype(str).str.strip().apply(get_text_id_from_text)
        df = pd.DataFrame({"majority": majority, "minority": minority, "dissenter": dissenter, "stratum": stratum}, index=text_id)
        return df[~df.index.duplicated()]

    def fold_metrics(self, predictions: pd.DataFrame, votes: pd.DataFrame) -> Dict[str, float]:
        """top-2 and confidence (overall and per stratum) and, on 2x1, mass and rank of the minority class and accuracy by who was right"""
        probs = predictions[[c for c in predictions.columns if c.startswith("prob_")]].to_numpy()
        y = predictions["label"].to_numpy().astype(int)
        info = votes.reindex(predictions["text_id"])
        stratum = info["stratum"].fillna("1x1x1").to_numpy()
        top2 = (np.argsort(-probs, axis=1)[:, :2] == y[:, None]).any(axis=1)
        confidence = probs.max(axis=1)

        metrics = {"top2": top2.mean(), "confidence": confidence.mean()}
        for s in ["3x0", "2x1"]:
            metrics[f"top2_{s}"] = top2[stratum == s].mean()
            metrics[f"confidence_{s}"] = confidence[stratum == s].mean()

        mask = stratum == "2x1"
        p, yy = probs[mask], y[mask]
        maj, mino = info["majority"].to_numpy()[mask].astype(int), info["minority"].to_numpy()[mask].astype(int)
        rows = np.arange(len(p))
        without_majority = p.copy()
        without_majority[rows, maj] = -1.0
        pred = p.argmax(axis=1)
        maj_right, min_right = yy == maj, yy == mino

        metrics.update({
            "p_majority_2x1": p[rows, maj].mean(),
            "p_minority_2x1": p[rows, mino].mean(),
            "minority_second_2x1": (without_majority.argmax(axis=1) == mino).mean(),
            "share_minority_right_2x1": min_right.mean(),
            "acc_majority_right_2x1": (pred[maj_right] == yy[maj_right]).mean(),
            "acc_minority_right_2x1": (pred[min_right] == yy[min_right]).mean(),
        })
        return {k: float(v) for k, v in metrics.items()}

    def load_folds(self) -> pd.DataFrame:
        """Long format (dataset, system, metric, fold, value), like RegimeComparison.load_folds"""
        rows = []
        for dataset in self.comparison.annotation_dates:
            votes = self.votes(dataset)
            for regime, run_dir in self.comparison.locate_runs(dataset).items():
                for path in sorted(Path(run_dir).rglob(PREDICTIONS_FILE)):
                    fold = int(self.FOLD_PATTERN.search(str(path)).group(1))
                    for metric, value in self.fold_metrics(pd.read_csv(path), votes).items():
                        rows.append({"dataset": dataset, "system": regime, "metric": metric, "fold": fold, "value": value})
        logger.info(f"DisagreementStructure: {len(rows)} valores por fold")
        return pd.DataFrame(rows)

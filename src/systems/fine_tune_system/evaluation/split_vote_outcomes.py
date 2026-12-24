"""Split Vote Outcomes - Regime outcomes on the 2x1 test texts split by the position of the reference (y = M, y = m, "nenhum") and top-2 entries/exits (RQ6, Section 6.1)"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.systems.fine_tune_system.evaluation.dissent_ranking import DissentRanking


class SplitVoteOutcomes:
    """
    Per-fold and per-reference-group metrics, in long format, for each regime
    Responsibilities: align the regimes' predictions per document, measure top-1, top-2 and p(y) per group and the top-2 entries/exits relative to the reference regime
    """

    GROUPS = {"y=M": "y == M", "y=m": "y == m", "nenhum": "(y != M) & (y != m)", "todos": "y == y"}
    ALGUM = {"algum": "(y == M) | (y == m)"}  # extra group of the top-2 interaction (exploratory), outside the stratum tables

    def __init__(self, ranking: DissentRanking, regimes: Dict[str, str], baseline: str = "aggregated", groups: Optional[Dict[str, str]] = None):
        self.ranking = ranking
        self.regimes = regimes  # training_mode → name in the paper
        self.baseline = baseline
        self.groups = groups or self.GROUPS

    def probabilities(self, dataset: str) -> Dict[str, Dict[int, pd.DataFrame]]:
        return self.ranking.probabilities(dataset, self.regimes)

    def load_folds(self, dataset: str) -> pd.DataFrame:
        """dataset, system, group, metric, fold, value; metrics: share, top1, top2, p_y, p_m, top2_entra, top2_sai, top2_liquido, contribuicao"""
        probs = self.probabilities(dataset)
        votes = self.ranking.structure.votes(dataset)
        rows = []
        for fold, base_pred in probs[self.baseline].items():
            info = votes.reindex(base_pred["text_id"]).reset_index(drop=True)
            split = info["stratum"].eq("2x1").to_numpy()
            docs = pd.DataFrame({"y": base_pred["label"][split].to_numpy(), "M": info["majority"][split].astype(int).to_numpy(),
                                 "m": info["minority"][split].astype(int).to_numpy()})
            in_top2 = {r: self.top_k(probs[r][fold], 2)[split] for r in self.regimes}
            for regime in self.regimes:
                p = probs[regime][fold].filter(like="prob_").to_numpy()[split]
                y, m = docs["y"].to_numpy(), docs["m"].to_numpy()
                top1 = p.argmax(axis=1) == y
                for group, query in self.groups.items():
                    mask = docs.eval(query).to_numpy()
                    entra = (in_top2[regime] & ~in_top2[self.baseline])[mask].mean()
                    sai = (~in_top2[regime] & in_top2[self.baseline])[mask].mean()
                    values = {
                        "share": mask.mean(), "top1": top1[mask].mean(), "top2": in_top2[regime][mask].mean(),
                        "p_y": p[mask, y[mask]].mean(), "p_m": p[mask, m[mask]].mean(), "top2_entra": entra, "top2_sai": sai,
                        "top2_liquido": entra - sai, "contribuicao": mask.mean() * (entra - sai),
                    }
                    rows += [{"dataset": dataset, "system": regime, "group": group, "metric": k, "fold": fold, "value": float(v)}
                             for k, v in values.items()]
        logger.info(f"[{dataset}] SplitVoteOutcomes: {len(rows)} valores")
        return pd.DataFrame(rows)

    @staticmethod
    def top_k(pred: pd.DataFrame, k: int) -> np.ndarray:
        """Indicator of y among the k highest-probability classes"""
        p = pred.filter(like="prob_").to_numpy()
        return (np.argsort(-p, axis=1)[:, :k] == pred["label"].to_numpy()[:, None]).any(axis=1)

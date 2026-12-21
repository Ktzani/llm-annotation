"""Split Vote Outcomes - Desfechos dos regimes nos 2x1 do teste separados pela posição da referência (y = M, y = m, nenhum) e entradas/saídas do top-2 (RQ6, Seção 6.1)"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.systems.fine_tune_system.evaluation.dissent_ranking import DissentRanking


class SplitVoteOutcomes:
    """
    Métricas por fold e grupo da referência, em formato longo, para cada regime
    Responsabilidades: alinhar as predições dos regimes por documento, medir top-1, top-2 e p(y) por grupo e as entradas/saídas do top-2 em relação ao regime de referência
    """

    GROUPS = {"y=M": "y == M", "y=m": "y == m", "nenhum": "(y != M) & (y != m)", "todos": "y == y"}
    ALGUM = {"algum": "(y == M) | (y == m)"}  # grupo extra da interação top-2 (exploratória), fora das tabelas dos estratos

    def __init__(self, ranking: DissentRanking, regimes: Dict[str, str], baseline: str = "aggregated", groups: Optional[Dict[str, str]] = None):
        self.ranking = ranking
        self.regimes = regimes  # training_mode → nome no artigo
        self.baseline = baseline
        self.groups = groups or self.GROUPS

    def probabilities(self, dataset: str) -> Dict[str, Dict[int, pd.DataFrame]]:
        return self.ranking.probabilities(dataset, self.regimes)

    def load_folds(self, dataset: str) -> pd.DataFrame:
        """dataset, system, group, metric, fold, value; métricas: share, top1, top2, p_y, p_m, top2_entra, top2_sai, top2_liquido, contribuicao"""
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
        """Indicador de y entre as k classes de maior probabilidade"""
        p = pred.filter(like="prob_").to_numpy()
        return (np.argsort(-p, axis=1)[:, :k] == pred["label"].to_numpy()[:, None]).any(axis=1)

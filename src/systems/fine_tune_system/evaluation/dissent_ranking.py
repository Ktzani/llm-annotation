"""Dissent Ranking - Ranking of the dissenter's alternative on the 2x1 test texts: (M, d) blocks, coverage, within-block AUROC and excess choice A_R (RQ6, Section 5.2 and Appendix C)"""

from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import rankdata

from src.systems.fine_tune_system.evaluation.disagreement_structure import DisagreementStructure
from src.systems.fine_tune_system.training.calibration import PREDICTIONS_FILE


class DissentRanking:
    """
    Ranking analyses over the 2x1 test texts of each fold
    Responsibilities: build the table of the 2x1 test texts (y, M, m, d) per fold, split the subsets (y = M, y = m, "nenhum"), measure the coverage of the eligible blocks and, per regime, the within-block AUROC and A_R
    """

    SUBSETS = {"y=M": "y == M", "y=m": "y == m", "nenhum": "(y != M) & (y != m)"}
    BLOCK_KEYS = {"y=M": ["M", "d"], "nenhum": ["M", "d", "y"]}  # in the secondary one, the block also fixes y

    def __init__(self, structure: DisagreementStructure, reference_regime: str = "aggregated"):
        self.structure = structure
        self.reference_regime = reference_regime  # run that defines each fold's test documents

    def split_votes(self, dataset: str) -> pd.DataFrame:
        """One row per 2x1 test text: fold, text_id, y (benchmark), M, m, d"""
        votes = self.structure.votes(dataset)
        run_dir = self.structure.comparison.locate_runs(dataset)[self.reference_regime]
        rows = []
        for path in sorted(Path(run_dir).rglob(PREDICTIONS_FILE)):
            fold = int(self.structure.FOLD_PATTERN.search(str(path)).group(1))
            test = pd.read_csv(path, usecols=["text_id", "label"])
            info = votes.reindex(test["text_id"]).reset_index(drop=True)
            split = info["stratum"].eq("2x1").to_numpy()
            rows.append(pd.DataFrame({
                "fold": fold, "text_id": test["text_id"][split].to_numpy(), "y": test["label"][split].to_numpy(),
                "M": info["majority"][split].astype(int).to_numpy(), "m": info["minority"][split].astype(int).to_numpy(),
                "d": info["dissenter"][split].to_numpy(),
            }))
        table = pd.concat(rows, ignore_index=True)
        logger.info(f"[{dataset}] {len(table)} ocorrências 2x1 no teste de {table['fold'].nunique()} folds")
        return table

    def subset(self, table: pd.DataFrame, name: str) -> pd.DataFrame:
        return table.query(self.SUBSETS[name])

    @staticmethod
    def block_pairs(alternatives: pd.Series) -> int:
        """Document pairs with distinct alternatives in the block: Σ_{c<c'} n(c)·n(c')"""
        n = alternatives.value_counts().to_numpy()
        return int((n.sum() ** 2 - (n ** 2).sum()) // 2)

    def coverage(self, table: pd.DataFrame, name: str) -> pd.DataFrame:
        """Per fold: documents, blocks, eligible blocks (≥ 2 distinct alternatives), eligible fractions and document pairs"""
        keys = self.BLOCK_KEYS[name]
        rows = []
        for fold, docs in self.subset(table, name).groupby("fold"):
            blocks = docs.groupby(keys)["m"].agg(n="size", alternatives="nunique", pairs=self.block_pairs)
            eligible = blocks[blocks["alternatives"] >= 2]
            rows.append({
                "fold": fold, "documentos": len(docs), "blocos": len(blocks), "blocos_elegiveis": len(eligible),
                "frac_blocos": len(eligible) / len(blocks), "frac_documentos": eligible["n"].sum() / len(docs),
                "pares": int(eligible["pairs"].sum()),
            })
        return pd.DataFrame(rows)

    def probabilities(self, dataset: str, regimes: Iterable[str]) -> Dict[str, Dict[int, pd.DataFrame]]:
        """regime → fold → predictions.csv (same documents, in the same order, in all regimes)"""
        runs = self.structure.comparison.locate_runs(dataset)
        probs = {
            regime: {int(self.structure.FOLD_PATTERN.search(str(path)).group(1)): pd.read_csv(path)
                     for path in sorted(Path(runs[regime]).rglob(PREDICTIONS_FILE))}
            for regime in regimes
        }
        reference = probs[self.reference_regime]
        for regime, folds in probs.items():
            for fold, pred in folds.items():
                assert pred["text_id"].equals(reference[fold]["text_id"]), f"{regime} fold {fold}: documentos diferentes"
        return probs

    def fold_docs(self, prediction: pd.DataFrame, votes: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Mask of the 2x1 texts in the fold's test set and the (y, M, m, d) table of those documents"""
        info = votes.reindex(prediction["text_id"]).reset_index(drop=True)
        split = info["stratum"].eq("2x1").to_numpy()
        docs = pd.DataFrame({
            "y": prediction["label"][split].to_numpy(), "M": info["majority"][split].astype(int).to_numpy(),
            "m": info["minority"][split].astype(int).to_numpy(), "d": info["dissenter"][split].to_numpy(),
        })
        return split, docs

    @staticmethod
    def pair_auroc(s_c: np.ndarray, s_other: np.ndarray) -> tuple[float, float]:
        """P(s_i > s_j) + ½ P(s_i = s_j), i ∈ I_c, j ∈ I_c' (Mann–Whitney), and the fraction of tied pairs"""
        ranks = rankdata(np.concatenate([s_c, s_other]))
        n_c, n_o = len(s_c), len(s_other)
        auroc = (ranks[:n_c].sum() - n_c * (n_c + 1) / 2) / (n_c * n_o)
        values, counts_c = np.unique(s_c, return_counts=True)
        counts_o = pd.Series(s_other).value_counts().reindex(values, fill_value=0).to_numpy()
        return float(auroc), float((counts_c * counts_o).sum() / (n_c * n_o))

    def within_block_auroc(self, docs: pd.DataFrame, logp: np.ndarray, keys: list[str]) -> Dict[str, float]:
        """U_R: AUROC per pair of alternatives weighted by n(c)·n(c') in the block and mean across blocks weighted by n_b"""
        block_scores, block_sizes, ties, pairs = [], [], 0.0, 0
        for _, block in docs.groupby(keys):
            alternatives = sorted(block["m"].unique())
            if len(alternatives) < 2:
                continue
            weighted, weights = 0.0, 0
            for c, other in combinations(alternatives, 2):
                rows = block.index.to_numpy()
                score = logp[rows, c] - logp[rows, other]  # s_R(i) = z(i, c) − z(i, c')
                is_c = block["m"].to_numpy() == c
                auroc, tie = self.pair_auroc(score[is_c], score[block["m"].to_numpy() == other])
                w = is_c.sum() * (block["m"].to_numpy() == other).sum()
                weighted, weights, ties, pairs = weighted + w * auroc, weights + w, ties + w * tie, pairs + w
            block_scores.append(weighted / weights)
            block_sizes.append(len(block))
        if not block_scores:
            return {"auroc": np.nan, "empates": np.nan}
        return {"auroc": float(np.average(block_scores, weights=block_sizes)), "empates": ties / pairs}

    @staticmethod
    def excess_choice(docs: pd.DataFrame, logp: np.ndarray, keys: list[str]) -> float:
        """A_R: mean of 1{a_R(i) = m_i} − f_b(a_R(i)), with a_R the highest-scoring class other than M and f_b from the subset"""
        masked = logp.copy()
        masked[np.arange(len(docs)), docs["M"].to_numpy()] = -np.inf
        choice = masked.argmax(axis=1)
        freq = docs.groupby(keys)["m"].value_counts(normalize=True)
        expected = [freq.get((*row, a), 0.0) for row, a in zip(docs[keys].itertuples(index=False), choice)]
        return float(np.mean((choice == docs["m"].to_numpy()) - np.array(expected)))

    def load_folds(self, dataset: str, regimes: Iterable[str]) -> pd.DataFrame:
        """dataset, system, subset, metric (auroc, empates, A_R), fold, value; subsets y = M ((M, d) blocks) and "nenhum" ((M, d, y) blocks)"""
        regimes = list(regimes)
        probs = self.probabilities(dataset, regimes)
        votes = self.structure.votes(dataset)
        rows = []
        for fold, base in probs[self.reference_regime].items():
            split, docs = self.fold_docs(base, votes)
            for regime in regimes:
                logp = np.log(probs[regime][fold].filter(like="prob_").to_numpy()[split])
                for name, keys in self.BLOCK_KEYS.items():
                    sub = self.subset(docs, name)
                    values = {**self.within_block_auroc(sub.reset_index(drop=True), logp[sub.index.to_numpy()], keys),
                              "A_R": self.excess_choice(sub.reset_index(drop=True), logp[sub.index.to_numpy()], keys)}
                    rows += [{"dataset": dataset, "system": regime, "subset": name, "metric": k, "fold": fold, "value": v}
                             for k, v in values.items()]
        logger.info(f"[{dataset}] DissentRanking: {len(rows)} valores")
        return pd.DataFrame(rows)

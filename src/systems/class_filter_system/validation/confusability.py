"""Confusability - Rebuilds the Phase 1 Top-k candidates, measures confusion between classes when the correct class is among them and splits the origin of the restricted annotation errors (RQ3)"""

from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from src.api.schemas.annotation_experiment.dataset import DatasetConfig
from src.config.class_filter import DEFAULT_HOLDOUT_FOLD_INDEX, DEFAULT_N_INNER_FOLDS, DEFAULT_TRAIN_FOLD_PATTERN, RANDOM_STATE
from src.systems.class_filter_system.classifiers.factory import get_class_filter
from src.systems.class_filter_system.folds.inner_split import inner_split
from src.utils.data_loader import load_hf_dataset_as_dataframe
from src.utils.get_text_id_from_text import get_text_id_from_text

INVALID = -1


class CandidateRebuilder:
    """
    Redoes Phase 1 of the two-phase pipeline (deterministic, no LLM), since the candidates are not saved to disk
    Responsibilities: load each training fold, repeat dedup + inner split + logistic regression and return the top-k per held-out text
    """

    def __init__(
        self,
        dataset: str,
        cache_dir: str = "data/.cache",
        k: int = 3,
        method: str = "logistic_regression",
        n_inner_folds: int = DEFAULT_N_INNER_FOLDS,
        holdout_fold_index: int = DEFAULT_HOLDOUT_FOLD_INDEX,
        random_state: int = RANDOM_STATE,
    ):
        self.dataset = dataset
        self.cache_dir = cache_dir
        self.k = k
        self.method = method
        self.n_inner_folds = n_inner_folds
        self.holdout_fold_index = holdout_fold_index
        self.random_state = random_state
        logger.debug(f"CandidateRebuilder: {dataset} k={k} seed={random_state}")

    def _load_train_fold(self, fold: int) -> Optional[pd.DataFrame]:
        config = DatasetConfig(hf_file=DEFAULT_TRAIN_FOLD_PATTERN.format(fold=fold), random_state=self.random_state)
        try:
            df, _ = load_hf_dataset_as_dataframe(self.dataset, self.cache_dir, config)
        except Exception:
            return None
        df = df.copy()
        df["text"] = df["text"].astype(str)
        df["text_id"] = df["text"].apply(get_text_id_from_text)
        return df.drop_duplicates(subset="text_id").reset_index(drop=True)

    def rebuild(self, fold: int) -> Optional[pd.DataFrame]:
        """Fold held-out with text_id, label and candidates (top-k in canonical order)"""
        df_train = self._load_train_fold(fold)
        if df_train is None:
            return None
        df_fit, df_holdout = inner_split(df_train, self.n_inner_folds, self.holdout_fold_index, self.random_state, "label")
        filt = get_class_filter(self.method, random_state=self.random_state)
        filt.fit(df_fit["text"].tolist(), df_fit["label"].tolist())
        candidates = filt.topk(df_holdout["text"].tolist(), k=self.k)
        return pd.DataFrame({
            "fold": fold,
            "text_id": df_holdout["text_id"].values,
            "label": df_holdout["label"].astype(int).values,
            "candidates": candidates,
        })

    def folds(self) -> Iterator[pd.DataFrame]:
        fold = 0
        while (df := self.rebuild(fold)) is not None:
            logger.info(f"[{self.dataset}] fold {fold}: {len(df)} candidatas reconstruídas")
            yield df
            fold += 1


class ConfusabilityAnalyzer:
    """
    Measures semantic confusion restricted to the texts whose correct class is among the candidates
    Responsibilities: P(ŷ≠y | y∈Top-k) overall and per class, conditional confusion matrix and entropy of the error distribution
    """

    def __init__(self, class_names: Dict[int, str]):
        self.class_names = class_names
        logger.debug(f"ConfusabilityAnalyzer: {len(class_names)} classes")

    @staticmethod
    def conditioned(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
        """Rows with y ∈ Top-k and a valid prediction"""
        in_topk = [y in c for y, c in zip(df["label"], df["candidates"])]
        return df[np.array(in_topk) & (df[pred_col] != INVALID)]

    def conditional_error(self, df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
        """P(ŷ≠y | y∈Top-k) per true class, with the 'global' row"""
        cond = self.conditioned(df, pred_col).assign(error=lambda d: d[pred_col] != d["label"])
        by_class = cond.groupby("label")["error"].agg(n="size", p_error="mean").reset_index()
        by_class["classe"] = by_class["label"].map(self.class_names)
        overall = pd.DataFrame([{"label": -99, "n": len(cond), "p_error": cond["error"].mean(), "classe": "global"}])
        return pd.concat([by_class, overall], ignore_index=True)

    def conditional_confusion(self, df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
        """y × ŷ matrix normalized by row, restricted to y∈Top-k"""
        cond = self.conditioned(df, pred_col)
        matrix = pd.crosstab(cond["label"], cond[pred_col], normalize="index")
        names = lambda idx: [self.class_names.get(int(i), str(i)) for i in idx]
        matrix.index, matrix.columns = names(matrix.index), names(matrix.columns)
        return matrix

    def error_entropy(self, df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
        """Normalized entropy (0 = errors concentrated on one target, 1 = spread) of each class's errors, with the main target"""
        errors = self.conditioned(df, pred_col)
        errors = errors[errors[pred_col] != errors["label"]]
        n_targets = max(len(self.class_names) - 1, 2)
        rows = []
        for label, group in errors.groupby("label"):
            p = group[pred_col].value_counts(normalize=True)
            rows.append({
                "classe": self.class_names[int(label)],
                "n_erros": len(group),
                "entropia_norm": self._entropy(p) / np.log2(n_targets),
                "alvo_principal": self.class_names[int(p.index[0])],
                "share_alvo_principal": p.iloc[0],
            })
        pairs = errors.groupby(["label", pred_col]).size()
        rows.append({
            "classe": "global (pares)",
            "n_erros": len(errors),
            "entropia_norm": self._entropy(pairs / pairs.sum()) / np.log2(len(self.class_names) * (len(self.class_names) - 1)),
            "alvo_principal": self._pair_name(pairs.idxmax()) if len(pairs) else None,
            "share_alvo_principal": pairs.max() / pairs.sum() if len(pairs) else np.nan,
        })
        return pd.DataFrame(rows)

    def top_pairs(self, df: pd.DataFrame, pred_col: str, n: int = 5) -> pd.DataFrame:
        """Most frequent (true → predicted) pairs among the conditional errors, with the cumulative share"""
        errors = self.conditioned(df, pred_col)
        errors = errors[errors[pred_col] != errors["label"]]
        pairs = errors.groupby(["label", pred_col]).size().sort_values(ascending=False)
        share = pairs / pairs.sum()
        return pd.DataFrame({
            "par": [self._pair_name(p) for p in pairs.index[:n]],
            "n": pairs.values[:n],
            "share": share.values[:n],
            "share_acumulado": share.cumsum().values[:n],
        })

    def _pair_name(self, pair: Tuple[int, int]) -> str:
        return f"{self.class_names[int(pair[0])]} → {self.class_names[int(pair[1])]}"

    @staticmethod
    def _entropy(p: pd.Series) -> float:
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())


class FilterErrorBreakdown:
    """
    Splits the restricted annotation errors by origin, pairing each text with the unrestricted annotation
    Responsibilities: classify the texts valid in both conditions into A/B/C1/C2/D and count per fold
    """

    # A: y∉Top-k, unrestricted was right | B: y∉Top-k, wrong in both | C1/C2: y∈Top-k, restricted wrong (unrestricted right / wrong) | D: restricted right
    GROUPS = ["A", "B", "C1", "C2", "D"]

    @staticmethod
    def classify(df: pd.DataFrame, restricted_col: str, unrestricted_col: str) -> pd.Series:
        """Group of each text (both predictions already valid)"""
        in_topk = np.array([y in c for y, c in zip(df["label"], df["candidates"])])
        hit_r = (df[restricted_col] == df["label"]).to_numpy()
        hit_u = (df[unrestricted_col] == df["label"]).to_numpy()
        assert not (hit_r & ~in_topk).any(), "anotação restrita acertou uma classe fora das candidatas"
        groups = np.select([~in_topk & hit_u, ~in_topk, ~hit_r & hit_u, ~hit_r], ["A", "B", "C1", "C2"], default="D")
        return pd.Series(groups, index=df.index)

    def fold_counts(self, df: pd.DataFrame, restricted_col: str, unrestricted_col: str) -> pd.DataFrame:
        """Per-fold counts over the texts valid in both conditions, with the errors the restriction fixes"""
        rows = []
        for fold, g in df.groupby("fold"):
            paired = g[g[restricted_col].ge(0) & g[unrestricted_col].ge(0)]
            counts = self.classify(paired, restricted_col, unrestricted_col).value_counts().reindex(self.GROUPS, fill_value=0)
            fixed = (paired[restricted_col] == paired["label"]) & (paired[unrestricted_col] != paired["label"])
            rows.append({"fold": fold, "n_holdout": len(g), "n_pareado": len(paired), **counts.to_dict(), "corrigidos": int(fixed.sum())})
        out = pd.DataFrame(rows)
        assert (out[self.GROUPS].sum(axis=1) == out["n_pareado"]).all(), "A + B + C + D ≠ textos pareados"
        out["C"] = out["C1"] + out["C2"]
        out["erros_restrita"] = out["A"] + out["B"] + out["C"]
        return out

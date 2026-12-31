"""Control Target Builders - RQ6 control targets (label smoothing, shuffled minority, permuted minority and restricted permuted minority) from the vote distribution"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


class ControlTargetBuilder:
    """
    Base of the controls: keeps the majority class fraction and redistributes the rest (the minority) among the other classes
    Responsibilities: validate the strict majority (3x0/2x1), split majority and rest and delegate the redistribution to the subclass
    """

    name = "control"

    def transform(self, df: pd.DataFrame, column: str = "soft_label") -> pd.DataFrame:
        """Takes the dataset with the vote distribution in `column` and returns the same dataset with the control target"""
        dist = np.array(df[column].tolist(), dtype=float)
        majority = dist.argmax(axis=1)
        share = dist.max(axis=1)
        if (share <= 0.5).any():
            raise ValueError(f"{self.name}: {(share <= 0.5).sum()} textos sem maioria estrita (1x1x1 deveriam ter sido removidos)")

        rest = 1.0 - share
        minority_rows = rest > 1e-9  # 2x1; in 3x0 the target is the same as in the other conditions
        target = np.zeros_like(dist)
        target[np.arange(len(dist)), majority] = share
        target[minority_rows] += self.redistribute(df[minority_rows], dist[minority_rows], majority[minority_rows], rest[minority_rows])

        logger.info(f"{self.name}: {minority_rows.sum()} textos 2x1 redistribuídos, {(~minority_rows).sum()} 3x0 inalterados")
        return df.assign(**{column: target.tolist()})

    def redistribute(self, df: pd.DataFrame, dist: np.ndarray, majority: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Mass of the rest per class (zero on the majority one) for the 2x1 rows"""
        raise NotImplementedError


class LabelSmoothingTargetBuilder(ControlTargetBuilder):
    """Label smoothing: the rest is split equally among all other classes (including the real minority one)"""

    name = "label_smoothing"

    def redistribute(self, df, dist, majority, rest):
        n_classes = dist.shape[1]
        mass = np.repeat((rest / (n_classes - 1))[:, None], n_classes, axis=1)
        mass[np.arange(len(dist)), majority] = 0.0
        return mass


class ShuffledMinorityTargetBuilder(ControlTargetBuilder):
    """
    Shuffled minority: the rest goes to a single class drawn among the non-majority ones
    Responsibilities: draw per document with a fixed seed (independent of order and set) and save/reuse the text → drawn class mapping
    """

    name = "shuffled_minority"

    def __init__(self, classes: list[int], seed: int, mapping_path: Optional[Path] = None):
        self.classes = list(classes)
        self.seed = seed
        self.mapping_path = Path(mapping_path) if mapping_path else None

    def draw(self, text_id: str, majority: int, n_classes: int) -> int:
        """Index drawn uniformly among the classes ≠ majority, with RNG seeded by (seed, text_id)"""
        rng = np.random.default_rng([self.seed, int(text_id[:8], 16)])
        candidates = [c for c in range(n_classes) if c != majority]
        return int(rng.choice(candidates))

    def redistribute(self, df, dist, majority, rest):
        n_classes = dist.shape[1]
        saved = self._load_mapping()
        drawn = np.array([
            self.classes.index(saved[tid]) if tid in saved else self.draw(tid, m, n_classes)
            for tid, m in zip(df["text_id"], majority)
        ])
        if (drawn == majority).any():
            raise ValueError(f"{self.name}: mapeamento salvo sorteou a classe majoritária")

        if not saved:  # resume: the original mapping is kept intact
            self._save_mapping(df, dist, majority, drawn)
        mass = np.zeros_like(dist)
        mass[np.arange(len(dist)), drawn] = rest
        return mass

    def _load_mapping(self) -> dict:
        if self.mapping_path is None or not self.mapping_path.exists():
            return {}
        logger.info(f"Mapeamento da minoria embaralhada reutilizado: {self.mapping_path}")
        mapping = pd.read_csv(self.mapping_path)
        return dict(zip(mapping["text_id"], mapping["drawn_label"]))

    def _save_mapping(self, df, dist, majority, drawn) -> None:
        """One row per 2x1 text: majority, real minority and drawn class (coincidences kept, no special handling)"""
        masked = dist.copy()
        masked[np.arange(len(dist)), majority] = -1.0
        original = masked.argmax(axis=1)
        mapping = pd.DataFrame({
            "text_id": df["text_id"].to_numpy(),
            "majority_label": [self.classes[i] for i in majority],
            "original_minority_label": [self.classes[i] for i in original],
            "drawn_label": [self.classes[i] for i in drawn],
        })
        mapping["drawn_is_original"] = mapping["drawn_label"] == mapping["original_minority_label"]
        logger.info(f"Minoria embaralhada: classe sorteada = minoria real em {mapping['drawn_is_original'].sum()}/{len(mapping)} textos (acaso)")
        if self.mapping_path is not None:
            mapping.to_csv(self.mapping_path, index=False, encoding="utf-8")
            logger.info(f"Mapeamento salvo em: {self.mapping_path} (seed={self.seed})")


class PermutedMinorityTargetBuilder(ControlTargetBuilder):
    """
    Permuted minority: in the 2x1 texts of the training fold, the minority is permuted among the documents of the same block (majority, dissenter)
    Responsibilities: identify the dissenter from the per-LLM votes, draw a uniform permutation per block and fold (fixed points allowed) and save the fold's mapping
    """

    name = "permuted_minority"

    def __init__(self, classes: list[int], seed: int, votes: pd.DataFrame, mapping_dir: Optional[Path] = None):
        self.classes = list(classes)
        self.seed = seed
        self.votes = votes  # index text_id, one vote column per LLM
        self.mapping_dir = Path(mapping_dir) if mapping_dir else None
        self.fold = 0

    def for_fold(self, fold: int, df: pd.DataFrame, column: str = "soft_label") -> pd.DataFrame:
        """Applies the control to a fold's training set (the permutation uses only the documents of that training set)"""
        self.fold = int(fold)
        return self.transform(df, column)

    def redistribute(self, df, dist, majority, rest):
        masked = dist.copy()
        masked[np.arange(len(dist)), majority] = -1.0
        minority = masked.argmax(axis=1)
        dissenter = self.dissenters(df["text_id"].to_numpy(), minority)

        permuted = minority.copy()
        models = sorted(self.votes.columns)
        for (m, d), idx in pd.DataFrame({"m": majority, "d": dissenter}).groupby(["m", "d"]).indices.items():
            idx = idx[np.argsort(df["text_id"].to_numpy()[idx])]  # order by text_id: independent of the dataset order
            rng = np.random.default_rng([self.seed, self.fold, int(m), models.index(d)])
            permuted[idx] = minority[idx][rng.permutation(len(idx))]

        self._save_mapping(df, majority, dissenter, minority, permuted)
        mass = np.zeros_like(dist)
        mass[np.arange(len(dist)), permuted] = rest
        return mass

    def dissenters(self, text_ids: np.ndarray, minority: np.ndarray) -> np.ndarray:
        """LLM whose vote is the minority class (exactly one per 2x1 text)"""
        votes = self.votes.loc[text_ids]
        is_dissenter = votes.to_numpy() == np.array(self.classes)[minority][:, None]
        if (is_dissenter.sum(axis=1) != 1).any():
            raise ValueError(f"{self.name}: {(is_dissenter.sum(axis=1) != 1).sum()} textos 2x1 sem dissidente único")
        return votes.columns.to_numpy()[is_dissenter.argmax(axis=1)]

    def _save_mapping(self, df, majority, dissenter, minority, permuted) -> None:
        """One row per 2x1 text of the fold's training set: block, real minority and permuted minority"""
        mapping = pd.DataFrame({
            "text_id": df["text_id"].to_numpy(),
            "majority_label": [self.classes[i] for i in majority],
            "dissenter": dissenter,
            "original_minority_label": [self.classes[i] for i in minority],
            "permuted_label": [self.classes[i] for i in permuted],
        })
        mapping["changed"] = mapping["permuted_label"] != mapping["original_minority_label"]
        logger.info(f"Minoria permutada (fold {self.fold}): {mapping['changed'].sum()}/{len(mapping)} alvos trocados")
        if self.mapping_dir is not None:
            self.mapping_dir.mkdir(parents=True, exist_ok=True)
            mapping.to_csv(self.mapping_dir / f"fold_{self.fold}.csv", index=False, encoding="utf-8")


class RestrictedPermutedMinorityTargetBuilder(PermutedMinorityTargetBuilder):
    """
    Restricted permuted minority: the block permutation of the permuted minority only on the fold's 2x1 training texts whose majority is the benchmark label
    Responsibilities: select those texts with the training texts' benchmark labels and delegate the permutation to the parent class (the other texts keep their votes)
    """

    name = "restricted_permuted_minority"

    def __init__(self, classes: list[int], seed: int, votes: pd.DataFrame, reference: pd.Series, mapping_dir: Optional[Path] = None):
        super().__init__(classes, seed, votes, mapping_dir)
        self.reference = reference  # index text_id, benchmark label of the training texts

    def for_fold(self, fold: int, df: pd.DataFrame, column: str = "soft_label") -> pd.DataFrame:
        dist = np.array(df[column].tolist(), dtype=float)
        majority = np.array(self.classes)[dist.argmax(axis=1)]
        selected = (dist.max(axis=1) < 1.0 - 1e-9) & (majority == self.reference.loc[df["text_id"]].to_numpy())
        logger.info(f"Minoria permutada restrita (fold {fold}): {selected.sum()}/{len(df)} textos 2x1 com majoritária = rótulo do benchmark")
        permuted = super().for_fold(fold, df[selected], column)
        return pd.concat([permuted, df[~selected]]).loc[df.index]

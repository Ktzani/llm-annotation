"""Control Target Builders - Alvos de controle da RQ6 (label smoothing, minoria embaralhada, minoria permutada e minoria permutada restrita) a partir da distribuição dos votos"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


class ControlTargetBuilder:
    """
    Base dos controles: mantém a fração da classe majoritária e redistribui o restante (a minoria) entre as demais classes
    Responsabilidades: validar a maioria estrita (3x0/2x1), separar majoritária e restante e delegar a redistribuição à subclasse
    """

    name = "control"

    def transform(self, df: pd.DataFrame, column: str = "soft_label") -> pd.DataFrame:
        """Recebe o dataset com a distribuição dos votos em `column` e devolve o mesmo dataset com o alvo de controle"""
        dist = np.array(df[column].tolist(), dtype=float)
        majority = dist.argmax(axis=1)
        share = dist.max(axis=1)
        if (share <= 0.5).any():
            raise ValueError(f"{self.name}: {(share <= 0.5).sum()} textos sem maioria estrita (1x1x1 deveriam ter sido removidos)")

        rest = 1.0 - share
        minority_rows = rest > 1e-9  # 2x1; nos 3x0 o alvo é igual ao das demais condições
        target = np.zeros_like(dist)
        target[np.arange(len(dist)), majority] = share
        target[minority_rows] += self.redistribute(df[minority_rows], dist[minority_rows], majority[minority_rows], rest[minority_rows])

        logger.info(f"{self.name}: {minority_rows.sum()} textos 2x1 redistribuídos, {(~minority_rows).sum()} 3x0 inalterados")
        return df.assign(**{column: target.tolist()})

    def redistribute(self, df: pd.DataFrame, dist: np.ndarray, majority: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Massa do restante por classe (zero na majoritária) para as linhas 2x1"""
        raise NotImplementedError


class LabelSmoothingTargetBuilder(ControlTargetBuilder):
    """Label smoothing: o restante é dividido igualmente entre todas as outras classes (inclusive a da minoria real)"""

    name = "label_smoothing"

    def redistribute(self, df, dist, majority, rest):
        n_classes = dist.shape[1]
        mass = np.repeat((rest / (n_classes - 1))[:, None], n_classes, axis=1)
        mass[np.arange(len(dist)), majority] = 0.0
        return mass


class ShuffledMinorityTargetBuilder(ControlTargetBuilder):
    """
    Minoria embaralhada: o restante vai para uma única classe sorteada entre as não majoritárias
    Responsabilidades: sortear por documento com semente fixa (independe da ordem e do conjunto) e salvar/reutilizar o mapeamento texto → classe sorteada
    """

    name = "shuffled_minority"

    def __init__(self, classes: list[int], seed: int, mapping_path: Optional[Path] = None):
        self.classes = list(classes)
        self.seed = seed
        self.mapping_path = Path(mapping_path) if mapping_path else None

    def draw(self, text_id: str, majority: int, n_classes: int) -> int:
        """Índice sorteado uniformemente entre as classes ≠ majoritária, com RNG semeado por (seed, text_id)"""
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

        if not saved:  # retomada: o mapeamento original é mantido intacto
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
        """Uma linha por texto 2x1: majoritária, minoria real e classe sorteada (coincidências mantidas, sem tratamento especial)"""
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
    Minoria permutada: nos 2x1 do fold de treino, a minoria é permutada entre os documentos do mesmo bloco (majoritária, dissidente)
    Responsabilidades: identificar o dissidente pelos votos por LLM, sortear uma permutação uniforme por bloco e fold (pontos fixos permitidos) e salvar o mapeamento do fold
    """

    name = "permuted_minority"

    def __init__(self, classes: list[int], seed: int, votes: pd.DataFrame, mapping_dir: Optional[Path] = None):
        self.classes = list(classes)
        self.seed = seed
        self.votes = votes  # index text_id, uma coluna de voto por LLM
        self.mapping_dir = Path(mapping_dir) if mapping_dir else None
        self.fold = 0

    def for_fold(self, fold: int, df: pd.DataFrame, column: str = "soft_label") -> pd.DataFrame:
        """Aplica o controle ao treino de um fold (a permutação usa só os documentos desse treino)"""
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
            idx = idx[np.argsort(df["text_id"].to_numpy()[idx])]  # ordem por text_id: independe da ordem do dataset
            rng = np.random.default_rng([self.seed, self.fold, int(m), models.index(d)])
            permuted[idx] = minority[idx][rng.permutation(len(idx))]

        self._save_mapping(df, majority, dissenter, minority, permuted)
        mass = np.zeros_like(dist)
        mass[np.arange(len(dist)), permuted] = rest
        return mass

    def dissenters(self, text_ids: np.ndarray, minority: np.ndarray) -> np.ndarray:
        """LLM cujo voto é a classe minoritária (exatamente uma por texto 2x1)"""
        votes = self.votes.loc[text_ids]
        is_dissenter = votes.to_numpy() == np.array(self.classes)[minority][:, None]
        if (is_dissenter.sum(axis=1) != 1).any():
            raise ValueError(f"{self.name}: {(is_dissenter.sum(axis=1) != 1).sum()} textos 2x1 sem dissidente único")
        return votes.columns.to_numpy()[is_dissenter.argmax(axis=1)]

    def _save_mapping(self, df, majority, dissenter, minority, permuted) -> None:
        """Uma linha por texto 2x1 do treino do fold: bloco, minoria real e minoria permutada"""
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
    Minoria permutada restrita: a permutação em blocos da minoria permutada só nos textos 2x1 do treino do fold cuja majoritária é o rótulo do benchmark
    Responsabilidades: selecionar esses textos com o rótulo do benchmark dos textos de treino e delegar a permutação à classe mãe (os demais textos mantêm os votos)
    """

    name = "restricted_permuted_minority"

    def __init__(self, classes: list[int], seed: int, votes: pd.DataFrame, reference: pd.Series, mapping_dir: Optional[Path] = None):
        super().__init__(classes, seed, votes, mapping_dir)
        self.reference = reference  # index text_id, rótulo do benchmark dos textos de treino

    def for_fold(self, fold: int, df: pd.DataFrame, column: str = "soft_label") -> pd.DataFrame:
        dist = np.array(df[column].tolist(), dtype=float)
        majority = np.array(self.classes)[dist.argmax(axis=1)]
        selected = (dist.max(axis=1) < 1.0 - 1e-9) & (majority == self.reference.loc[df["text_id"]].to_numpy())
        logger.info(f"Minoria permutada restrita (fold {fold}): {selected.sum()}/{len(df)} textos 2x1 com majoritária = rótulo do benchmark")
        permuted = super().for_fold(fold, df[selected], column)
        return pd.concat([permuted, df[~selected]]).loc[df.index]

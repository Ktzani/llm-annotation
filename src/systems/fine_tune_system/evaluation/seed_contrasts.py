"""Seed Contrasts - Diferenças entre regimes por fold e semente, resumidas por semente e consolidadas pela média entre sementes dentro do fold (RQ6, sementes 42–44)"""

from typing import Iterable, Tuple

import pandas as pd

from src.systems.fine_tune_system.evaluation.paired_comparator import PairedSystemComparator


class SeedContrasts:
    """
    Contrastes A − B pareados por fold dentro de cada semente
    Responsabilidades: calcular as diferenças por fold e semente, resumir com Nadeau–Bengio (por semente ou consolidado) e consolidar só os folds com todas as sementes do contraste
    """

    KEY = ["dataset", "family", "group", "metric"]

    def __init__(self, nb_ratio: float = 1 / 9):
        self.nb_ratio = nb_ratio
        self.comparator = PairedSystemComparator()

    def contrasts(self, folds: pd.DataFrame, pairs: Iterable[Tuple[str, str]]) -> pd.DataFrame:
        """folds: seed, dataset, system, family, group, metric, fold, value → seed, KEY, fold, A, B, delta"""
        wide = folds.assign(group=folds["group"].fillna("")).pivot_table(index=["seed", *self.KEY, "fold"], columns="system", values="value")
        rows = [(wide[a] - wide[b]).dropna().rename("delta").reset_index().assign(A=a, B=b) for a, b in pairs if a in wide and b in wide]
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def summarize(self, deltas: pd.DataFrame, by: Iterable[str], ci_bonferroni: int) -> pd.DataFrame:
        """Média, IC (NB, Bonferroni no IC), p bilateral e folds positivos sobre os folds de cada grupo"""
        rows = []
        for key, g in deltas.groupby(list(by)):
            m, lo, hi, p = self.comparator.corrected_diff(g["delta"], self.nb_ratio, ci_bonferroni)
            rows.append({**dict(zip(by, key)), "n_folds": len(g), "diff_mean": m, "diff_ci_low": lo, "diff_ci_high": hi,
                         "t_paired_p": p, "folds_positivos": int((g["delta"] > 0).sum())})
        return pd.DataFrame(rows)

    def consolidate(self, deltas: pd.DataFrame, ci_bonferroni: int) -> pd.DataFrame:
        """Média entre sementes dentro de cada fold e depois o resumo; 'sementes' lista as sementes usadas"""
        key = [*self.KEY, "A", "B"]
        seeds = deltas.groupby(key)["seed"].apply(lambda s: ", ".join(str(int(x)) for x in sorted(s.unique()))).rename("sementes")
        per_fold = deltas.groupby([*key, "fold"]).agg(delta=("delta", "mean"), n=("seed", "nunique")).reset_index()
        per_fold = per_fold.merge(seeds.reset_index(), on=key)
        per_fold = per_fold[per_fold["n"] == per_fold["sementes"].str.count(",") + 1]  # só folds com todas as sementes do contraste
        return self.summarize(per_fold, [*key, "sementes"], ci_bonferroni)

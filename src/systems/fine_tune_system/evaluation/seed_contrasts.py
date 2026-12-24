"""Seed Contrasts - Differences between regimes per fold and seed, summarized per seed and consolidated by the mean across seeds within the fold (RQ6, seeds 42–44)"""

from typing import Iterable, Tuple

import pandas as pd

from src.systems.fine_tune_system.evaluation.paired_comparator import PairedSystemComparator


class SeedContrasts:
    """
    A − B contrasts paired by fold within each seed
    Responsibilities: compute the differences per fold and seed, summarize with Nadeau–Bengio (per seed or consolidated) and consolidate only the folds with all of the contrast's seeds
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
        """Mean, CI (NB, Bonferroni on the CI), two-sided p and positive folds over each group's folds"""
        rows = []
        for key, g in deltas.groupby(list(by)):
            m, lo, hi, p = self.comparator.corrected_diff(g["delta"], self.nb_ratio, ci_bonferroni)
            rows.append({**dict(zip(by, key)), "n_folds": len(g), "diff_mean": m, "diff_ci_low": lo, "diff_ci_high": hi,
                         "t_paired_p": p, "folds_positivos": int((g["delta"] > 0).sum())})
        return pd.DataFrame(rows)

    def consolidate(self, deltas: pd.DataFrame, ci_bonferroni: int) -> pd.DataFrame:
        """Mean across seeds within each fold and then the summary; 'sementes' lists the seeds used"""
        key = [*self.KEY, "A", "B"]
        seeds = deltas.groupby(key)["seed"].apply(lambda s: ", ".join(str(int(x)) for x in sorted(s.unique()))).rename("sementes")
        per_fold = deltas.groupby([*key, "fold"]).agg(delta=("delta", "mean"), n=("seed", "nunique")).reset_index()
        per_fold = per_fold.merge(seeds.reset_index(), on=key)
        per_fold = per_fold[per_fold["n"] == per_fold["sementes"].str.count(",") + 1]  # only folds with all of the contrast's seeds
        return self.summarize(per_fold, [*key, "sementes"], ci_bonferroni)

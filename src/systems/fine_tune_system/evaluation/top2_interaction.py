"""Top-2 Interaction - Contraste exploratório de top-2 nos 2x1 entre 'algum LLM acerta a referência' e 'todos erram' (RQ6, fora da família dos seis testes)"""

from typing import Iterable, Tuple

import pandas as pd

from src.systems.fine_tune_system.evaluation.paired_comparator import PairedSystemComparator


class Top2Interaction:
    """
    Diferenças de top-2 (A − B, em pontos) por fold e semente nos grupos algum / nenhum / total e a interação algum − nenhum
    Responsabilidades: calcular os contrastes dentro de cada fold e semente, resumir com Nadeau–Bengio e consolidar as sementes pela média dentro do fold
    """

    GROUPS = ["algum", "nenhum", "todos"]

    def __init__(self, nb_ratio: float = 1 / 9, ci_bonferroni: int = 2):
        self.nb_ratio, self.ci_bonferroni = nb_ratio, ci_bonferroni
        self.comparator = PairedSystemComparator()

    def contrasts(self, folds: pd.DataFrame, pairs: Iterable[Tuple[str, str]]) -> pd.DataFrame:
        """folds: estratos 2x1 em formato longo com coluna seed → seed, dataset, fold, A, B, grupo, delta_pp"""
        top2 = folds[(folds.metric == "top2") & folds.group.isin(self.GROUPS)]
        wide = top2.pivot_table(index=["seed", "dataset", "fold", "group"], columns="system", values="value")
        rows = []
        for a, b in pairs:
            if a not in wide or b not in wide:
                continue
            delta = (100 * (wide[a] - wide[b])).dropna().unstack("group")
            delta = delta.rename(columns={"todos": "total"}).assign(interacao=delta["algum"] - delta["nenhum"])
            rows.append(delta.stack().rename("delta_pp").reset_index().assign(A=a, B=b))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def summarize(self, deltas: pd.DataFrame, by: Iterable[str]) -> pd.DataFrame:
        """Média, IC (NB + Bonferroni) e p sobre os folds, com a contagem de folds positivos"""
        rows = []
        for key, g in deltas.groupby(list(by)):
            m, lo, hi, p = self.comparator.corrected_diff(g.delta_pp, self.nb_ratio, self.ci_bonferroni)
            rows.append({**dict(zip(by, key)), "n_folds": len(g), "delta_pp": m, "li_pp": lo, "ls_pp": hi, "p": p,
                         "folds_positivos": int((g.delta_pp > 0).sum())})
        return pd.DataFrame(rows)

    def consolidate(self, deltas: pd.DataFrame) -> pd.DataFrame:
        """Média entre sementes dentro de cada fold (só folds com todas as sementes do contraste) e depois o resumo"""
        key = ["dataset", "A", "B", "group", "fold"]
        n_seeds = deltas.groupby(["dataset", "A", "B"]).seed.transform("nunique")
        per_fold = deltas.assign(n=n_seeds).groupby(key).agg(delta_pp=("delta_pp", "mean"), seeds=("seed", "nunique"), n=("n", "first"))
        per_fold = per_fold[per_fold.seeds == per_fold.n].reset_index()
        out = self.summarize(per_fold, ["dataset", "A", "B", "group"])
        used = deltas.groupby(["dataset", "A", "B"]).seed.apply(lambda s: ", ".join(str(int(x)) for x in sorted(s.unique()))).rename("lista_sementes")
        return out.merge(per_fold.groupby(["dataset", "A", "B"]).seeds.first().rename("sementes").reset_index()).merge(used.reset_index())

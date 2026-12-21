"""Paired Support - Apoio humano à minoria (m = y) e à maioria M no grupo B, diferença pareada estratificada e comparação entre períodos de rodadas (Apêndice B)"""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa


class PairedSupport:
    """
    Lê o Excel consolidado do painel e o registro de amostragem de um dataset
    Responsabilidades: apoio por rótulo (≥ 2 avaliadores distintos em qualquer etapa), proporções estratificadas por classe de referência, diferença pareada apoio(m) − apoio(M) e concordância por período
    """

    MIN_SUPPORT = 2  # avaliadores distintos que escolhem o rótulo em 1ª ou 2ª etapa

    def __init__(self, workbook: Path, sampling: Path, confidence: float = 0.95, pseudo_count: float = 0.25):
        sheets = pd.read_excel(workbook, sheet_name=None)
        self.responses = sheets["respostas_individuais"]
        self.closed_round = int(sheets["historico"]["rodada"].max())  # só rodadas completas (fechadas)
        docs = sheets["consolidado_documentos"]
        self.documents = docs[docs["completo"].astype(bool) & (docs["rodada"] <= self.closed_round)].copy()
        self.strata_sizes = json.loads(Path(sampling).read_text(encoding="utf-8"))["strata_sizes"]
        self.z = float(norm.ppf(1 - (1 - confidence) / 2))
        self.pseudo_count = pseudo_count
        logger.info(f"PairedSupport: {len(self.documents)} documentos completos até a rodada {self.closed_round}")

    def readers_by_label(self) -> pd.Series:
        """(id_anonimo, rótulo) → nº de avaliadores distintos que escolheram o rótulo em alguma etapa"""
        r = self.responses
        first = r[["id_anonimo", "avaliador", "rotulo_escolhido"]].rename(columns={"rotulo_escolhido": "rotulo"})
        second = r.loc[r["outro_rotulo_possivel"].eq("sim"), ["id_anonimo", "avaliador", "qual_outro_rotulo"]]
        both = pd.concat([first, second.rename(columns={"qual_outro_rotulo": "rotulo"})]).dropna()
        return both.drop_duplicates().groupby(["id_anonimo", "rotulo"])["avaliador"].nunique()

    def group_b(self) -> pd.DataFrame:
        """Documentos do grupo B com o apoio à minoria (= referência) e à maioria das LLMs e a diferença D = apoio(m) − apoio(M)"""
        readers = self.readers_by_label()
        b = self.documents[self.documents["grupo"] == "B"].copy()
        count = lambda ids, labels: np.array([readers.get((i, l), 0) for i, l in zip(ids, labels)])
        b["apoio_m"] = count(b["id_anonimo"], b["classe_referencia"]) >= self.MIN_SUPPORT
        b["apoio_M"] = count(b["id_anonimo"], b["rotulo_consolidado"]) >= self.MIN_SUPPORT
        b["diferenca"] = b["apoio_m"].astype(int) - b["apoio_M"].astype(int)
        return b

    def stratified(self, docs: pd.DataFrame, column: str, group: str, proportion: bool) -> Dict[str, float]:
        """θ̂ = Σ W_h θ̂_h por classe de referência; V_h com pseudo-contagem (proporção) ou variância amostral (diferença)"""
        sizes = {int(h): n for h, n in self.strata_sizes[group].items()}
        rows = []
        for h, values in docs.groupby("rotulo_referencia")[column]:
            v, n = values.astype(float), len(values)
            if proportion:
                p = (v.sum() + self.pseudo_count) / (n + 2 * self.pseudo_count)
                var = p * (1 - p) / n
            else:
                var = v.var(ddof=1) / n if n > 1 else 1.0 / n  # n_h = 1: variância máxima de D ∈ {−1, 0, 1}
            rows.append({"N_h": sizes[int(h)], "theta_h": v.mean(), "var_h": var})
        s = pd.DataFrame(rows)
        w = s["N_h"] / s["N_h"].sum()  # renormalizado entre os estratos com amostra
        theta, moe = float((w * s["theta_h"]).sum()), float(self.z * np.sqrt((w ** 2 * s["var_h"]).sum()))
        return {"estimativa": theta, "moe": moe, "ic_inferior": theta - moe, "ic_superior": theta + moe, "n": int(len(docs))}

    def support_table(self, rounds: Optional[range] = None) -> pd.DataFrame:
        """Grupo B: só m, só M, ambos, nenhum, apoio a m, apoio a M e a diferença pareada apoio(m) − apoio(M)"""
        b = self.group_b()
        if rounds is not None:
            b = b[b["rodada"].isin(rounds)]
        b = b.assign(so_m=b["apoio_m"] & ~b["apoio_M"], so_M=~b["apoio_m"] & b["apoio_M"],
                     ambos=b["apoio_m"] & b["apoio_M"], nenhum=~b["apoio_m"] & ~b["apoio_M"])
        rows = {c: self.stratified(b, c, "B", proportion=True) for c in ["so_m", "so_M", "ambos", "nenhum", "apoio_m", "apoio_M"]}
        rows["diferenca_m_menos_M"] = self.stratified(b, "diferenca", "B", proportion=False)
        return pd.DataFrame(rows).T.rename_axis("medida").reset_index()

    def fleiss(self, doc_ids) -> Dict[str, float]:
        """κ de Fleiss e acordo unânime da 1ª escolha nos documentos indicados"""
        table = self.responses[self.responses["id_anonimo"].isin(doc_ids)].pivot(
            index="id_anonimo", columns="avaliador", values="rotulo_escolhido").dropna()
        codes = table.apply(lambda col: pd.Categorical(col, categories=sorted(set(table.values.ravel()))).codes)
        with np.errstate(invalid="ignore", divide="ignore"):
            kappa = float(fleiss_kappa(aggregate_raters(codes.to_numpy())[0])) if len(table) > 1 else np.nan
        return {"kappa_fleiss": kappa, "acordo_unanime": float((table.nunique(axis=1) == 1).mean())}

    def periods(self, last_early_round: int = 4) -> pd.DataFrame:
        """Por grupo e período (rodadas 1–4 × posteriores completas): n, κ, acordo unânime e, no grupo B, a diferença apoio(m) − apoio(M)"""
        rows = []
        for group, docs in self.documents.groupby("grupo"):
            last = int(docs["rodada"].max())  # última rodada do grupo (grupos que pararam antes não vão até closed_round)
            late = f"rodada {last}" if last == last_early_round + 1 else f"rodadas {last_early_round + 1}–{last}"
            periods = {f"rodadas 1–{last_early_round}": range(1, last_early_round + 1), late: range(last_early_round + 1, last + 1)}
            for name, rounds in periods.items():
                ids = docs.loc[docs["rodada"].isin(rounds), "id_anonimo"]
                if ids.empty:
                    continue
                row = {"grupo": group, "periodo": name, "n": len(ids), **self.fleiss(ids)}
                if group == "B":
                    diff = self.support_table(rounds).set_index("medida").loc["diferenca_m_menos_M"]
                    row.update({"diferenca_m_menos_M": diff["estimativa"], "diferenca_moe": diff["moe"]})
                rows.append(row)
        return pd.DataFrame(rows)

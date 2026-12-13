"""
Situation Classifier - Classifica cada documento nos cinco desfechos do RQ4
"""
from collections import Counter
from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger


class SituationClassifier:
    """
    Deriva a situação de cada documento a partir das respostas dos avaliadores.

    Apoio de um rótulo = nº de avaliadores que o escolheram ou o indicaram como
    outro rótulo possível. O "lado oposto do conflito" é o rótulo das LLMs quando
    a maioria escolheu a referência, e a referência caso contrário; se referência
    e LLMs coincidem (grupo C), é o alternativo com mais apoio.

    Regras (em ordem; a primeira que se aplica decide):
    - insufficient_information: maioria escolheu a opção de informação insuficiente
    - unresolved_disagreement: sem maioria (cada avaliador escolheu um rótulo); é ausência de
      decisão, não evidência de ambiguidade, por isso fica separado de genuine_ambiguity
    - genuine_ambiguity: maioria escolheu um rótulo e o lado oposto do conflito tem apoio da maioria
    - benchmark_correct: maioria = referência
    - benchmark_mislabeling: maioria = outra classe

    Indicadores extras, que não mudam o desfecho (0/1; documentos sem maioria contam 0):
    - new_class_accepted: alguma classe fora do conflito (nem a da maioria, nem o lado oposto, nem
      referência, nem LLMs, nem informação insuficiente) tem apoio da maioria; new_class diz qual
    - third_class_majority: a maioria escolheu uma classe que não é a referência nem a das LLMs
      (só grupos A e B; no grupo C referência = LLMs e o indicador fica vazio)

    Divisão do apoio (todo documento completo com referência ≠ LLMs, com ou sem maioria): qual dos
    dois lados do conflito tem apoio ≥ min_support — só a referência, só as LLMs, os dois ou nenhum
    (as quatro somam 1). No grupo B a referência é a minoria das LLMs.
    """

    SITUATIONS = (
        "benchmark_correct",
        "benchmark_mislabeling",
        "genuine_ambiguity",
        "unresolved_disagreement",
        "insufficient_information",
    )
    INDICATORS = ("new_class_accepted", "third_class_majority")
    # Indicadores que só existem quando referência e LLMs divergem (grupos A e B)
    SUPPORT_SPLIT = ("support_reference_only", "support_llm_only", "support_both", "support_neither")
    CONFLICT_ONLY = ("third_class_majority", *SUPPORT_SPLIT)

    def __init__(self, n_evaluators: int, insufficient_option: str):
        self.min_support = n_evaluators // 2 + 1
        self.insufficient_option = insufficient_option
        logger.debug(f"SituationClassifier inicializado (apoio mínimo={self.min_support})")

    @staticmethod
    def _support(answers: pd.DataFrame) -> Counter:
        """Apoio por rótulo, contando cada avaliador no máximo uma vez por rótulo."""
        support = Counter()
        for _, a in answers.iterrows():
            labels = {a["rotulo_escolhido"]}
            if a["outro_rotulo_possivel"] == "sim" and pd.notna(a["qual_outro_rotulo"]):
                labels.add(a["qual_outro_rotulo"])
            support.update(l for l in labels if pd.notna(l))
        return support

    def _opposite(self, majority: str, reference: str, consolidated: str, support: Counter) -> Optional[str]:
        if reference != consolidated:
            return consolidated if majority == reference else reference
        others = [(n, l) for l, n in support.items() if l not in (majority, self.insufficient_option)]
        return max(others)[1] if others else None

    def _new_class(
        self, majority: str, opposite: Optional[str], reference: str, consolidated: str, support: Counter
    ) -> Optional[str]:
        """Classe fora do conflito com apoio da maioria (mesmo desempate do _opposite)."""
        # Referência e LLMs são sempre do conflito (ex.: maioria numa 3ª classe, LLMs fora do _opposite)
        excluded = {majority, opposite, reference, consolidated, self.insufficient_option}
        others = [(n, l) for l, n in support.items() if l not in excluded and n >= self.min_support]
        return max(others)[1] if others else None

    def _classify_doc(self, doc: pd.Series, answers: pd.DataFrame) -> Dict:
        if not doc["completo"]:
            return {"situacao": np.nan, "rotulo_oposto": np.nan, "apoio_oposto": np.nan,
                    "new_class_accepted": np.nan, "new_class": np.nan, "third_class_majority": np.nan}
        reference, consolidated = doc["classe_referencia"], doc["rotulo_consolidado"]
        in_conflict = reference != consolidated
        no_majority = {"rotulo_oposto": np.nan, "apoio_oposto": np.nan, "new_class_accepted": False,
                       "new_class": np.nan, "third_class_majority": False if in_conflict else np.nan}
        if doc["rotulo_humano"] == self.insufficient_option:
            return {"situacao": "insufficient_information", **no_majority}
        if pd.isna(doc["rotulo_humano"]):
            return {"situacao": "unresolved_disagreement", **no_majority}

        support = self._support(answers)
        majority = doc["rotulo_humano"]
        opposite = self._opposite(majority, reference, consolidated, support)
        opposite_support = support.get(opposite, 0) if opposite else 0

        if opposite and opposite_support >= self.min_support:
            situation = "genuine_ambiguity"
        elif majority == doc["classe_referencia"]:
            situation = "benchmark_correct"
        else:
            situation = "benchmark_mislabeling"
        new_class = self._new_class(majority, opposite, reference, consolidated, support)
        third = majority not in (reference, consolidated) if in_conflict else np.nan
        return {"situacao": situation, "rotulo_oposto": opposite, "apoio_oposto": opposite_support,
                "new_class_accepted": new_class is not None, "new_class": new_class or np.nan,
                "third_class_majority": third}

    def _support_split(self, doc: pd.Series, answers: pd.DataFrame) -> Dict:
        """Apoio da referência e das LLMs e em qual das quatro situações o documento cai."""
        reference, consolidated = doc["classe_referencia"], doc["rotulo_consolidado"]
        if not doc["completo"] or reference == consolidated:
            return {"support_reference": np.nan, "support_llm": np.nan, **dict.fromkeys(self.SUPPORT_SPLIT, np.nan)}
        support = self._support(answers)
        ref_ok = support.get(reference, 0) >= self.min_support
        llm_ok = support.get(consolidated, 0) >= self.min_support
        flags = (ref_ok and not llm_ok, llm_ok and not ref_ok, ref_ok and llm_ok, not (ref_ok or llm_ok))
        return {"support_reference": support.get(reference, 0), "support_llm": support.get(consolidated, 0),
                **{k: float(v) for k, v in zip(self.SUPPORT_SPLIT, flags)}}

    def classify(self, responses: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
        """Acrescenta situação, lado oposto do conflito e indicadores 0/1 por situação."""
        by_doc = {i: g for i, g in responses.groupby("id_anonimo")}
        empty = responses.head(0)

        rows = []
        for _, doc in docs.iterrows():
            answers = by_doc.get(doc["id_anonimo"], empty)
            rows.append({**self._classify_doc(doc, answers), **self._support_split(doc, answers)})
        out = pd.concat([docs.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

        for situation in self.SITUATIONS:
            out[situation] = np.where(out["situacao"].notna(), out["situacao"] == situation, np.nan)
        for indicator in self.INDICATORS:
            out[indicator] = out[indicator].astype(float)

        counts = out["situacao"].value_counts().to_dict()
        extras = {i: int(out[i].sum()) for i in self.INDICATORS}
        logger.info(f"Situações (documentos completos): {counts} | indicadores extras: {extras}")
        return out

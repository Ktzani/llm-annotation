"""
Situation Classifier - Classifies each document into the five RQ4 outcomes
"""
from collections import Counter
from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger


class SituationClassifier:
    """
    Derives the situation of each document from the evaluators' answers.

    Support of a label = number of evaluators who chose it or marked it as
    another possible label. The "opposite side of the conflict" is the LLM label when
    the majority chose the reference, and the reference otherwise; if reference
    and LLMs coincide (group C), it is the alternative with the most support.

    Rules (in order; the first one that applies decides):
    - insufficient_information: majority chose the insufficient information option
    - unresolved_disagreement: no majority (each evaluator chose a label); it is a lack of
      decision, not evidence of ambiguity, so it is kept apart from genuine_ambiguity
    - genuine_ambiguity: majority chose a label and the opposite side of the conflict has majority support
    - benchmark_correct: majority = reference
    - benchmark_mislabeling: majority = another class

    Extra indicators, which do not change the outcome (0/1; documents without a majority count 0):
    - new_class_accepted: some class outside the conflict (neither the majority's, nor the opposite side, nor
      reference, nor LLMs, nor insufficient information) has majority support; new_class says which
    - third_class_majority: the majority chose a class that is neither the reference nor the LLMs'
      (groups A and B only; in group C reference = LLMs and the indicator stays empty)

    Support split (every complete document with reference ≠ LLMs, with or without a majority): which of
    the two sides of the conflict has support ≥ min_support — only the reference, only the LLMs, both or neither
    (the four sum to 1). In group B the reference is the LLM minority.
    """

    SITUATIONS = (
        "benchmark_correct",
        "benchmark_mislabeling",
        "genuine_ambiguity",
        "unresolved_disagreement",
        "insufficient_information",
    )
    INDICATORS = ("new_class_accepted", "third_class_majority")
    # Indicators that only exist when reference and LLMs diverge (groups A and B)
    SUPPORT_SPLIT = ("support_reference_only", "support_llm_only", "support_both", "support_neither")
    CONFLICT_ONLY = ("third_class_majority", *SUPPORT_SPLIT)

    def __init__(self, n_evaluators: int, insufficient_option: str):
        self.min_support = n_evaluators // 2 + 1
        self.insufficient_option = insufficient_option
        logger.debug(f"SituationClassifier inicializado (apoio mínimo={self.min_support})")

    @staticmethod
    def _support(answers: pd.DataFrame) -> Counter:
        """Support per label, counting each evaluator at most once per label."""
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
        """Class outside the conflict with majority support (same tie-break as _opposite)."""
        # Reference and LLMs always belong to the conflict (e.g., majority in a 3rd class, LLMs outside _opposite)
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
        """Reference and LLM support and which of the four situations the document falls into."""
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
        """Adds situation, opposite side of the conflict and 0/1 indicators per situation."""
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

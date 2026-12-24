"""
Annotation filtering by Instance Selection.

High-level interface that applies an instance selection method (by
default, biO-IS) over a DataFrame annotated by the LLMs, filtering redundant
and noisy instances based on the aggregated consensus column
(`resolved_annotation`).

Generic for the whole framework: depends only on the text, aggregated label
and id columns — not on the individual models that produced the annotation.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from loguru import logger

from src.config.instance_selection import (
    DEFAULT_IS_METHOD,
    ID_COLUMN,
    INVALID_LABEL,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEXT_COLUMN,
)
from src.utils.text_vectorizer import TextVectorizer
from src.systems.instance_selection_system.selection.selector_factory import get_selector


@dataclass
class FilterResult:
    """Result of the instance selection filtering."""

    filtered_df: pd.DataFrame                 # kept instances (clean set)
    removed_df: pd.DataFrame                  # removed instances (+ removal_reason)
    excluded_df: pd.DataFrame                 # excluded from selection (no label / invalid)
    stats: dict = field(default_factory=dict)  # filtering metrics


class AnnotationFilter:
    """Applies instance selection over an annotated DataFrame."""

    def __init__(
        self,
        method: str = DEFAULT_IS_METHOD,
        text_column: str = TEXT_COLUMN,
        label_column: str = LABEL_COLUMN,
        id_column: str = ID_COLUMN,
        invalid_label=INVALID_LABEL,
        drop_invalid: bool = True,
        random_state: int = RANDOM_STATE,
        **selector_overrides,
    ):
        self.method = method
        self.text_column = text_column
        self.label_column = label_column
        self.id_column = id_column
        self.invalid_label = invalid_label
        self.drop_invalid = drop_invalid
        self.random_state = random_state
        self.selector_overrides = selector_overrides

    # ------------------------------------------------------------------
    def filter(self, df: pd.DataFrame) -> FilterResult:
        self._validate(df)
        df = df.reset_index(drop=True)
        n_total = len(df)

        # 1. Separates instances without a valid label (they do not enter the selection).
        labeled, excluded = self._split_unlabeled(df)
        logger.info(
            f"{len(labeled)} instâncias rotuladas | {len(excluded)} excluídas "
            f"(sem consenso / rótulo inválido)"
        )

        if len(labeled) < 2 or labeled[self.label_column].nunique() < 2:
            logger.warning("Poucas instâncias/classes — filtragem ignorada.")
            stats = self._build_stats(n_total, labeled, labeled, labeled.iloc[:0], excluded, None, None)
            return FilterResult(labeled, labeled.iloc[:0].copy(), excluded, stats)

        # 2. Encodes the labels to 0..n-1 (required by the algorithm).
        encoder = LabelEncoder()
        y = encoder.fit_transform(labeled[self.label_column].astype(int).values)

        # 3. Vectorizes the texts (TF-IDF).
        X = TextVectorizer().fit_transform(labeled[self.text_column].astype(str).values)

        # 4. Instance selection.
        selector = get_selector(
            self.method, random_state=self.random_state, **self.selector_overrides
        )
        selector.fit(X, y)

        mask = selector.mask
        kept = labeled[mask].copy()
        removed = self._annotate_removal_reason(labeled, labeled[~mask].copy(), selector)

        stats = self._build_stats(n_total, labeled, kept, removed, excluded, selector, encoder)
        self._log_stats(stats)

        return FilterResult(
            filtered_df=kept,
            removed_df=removed,
            excluded_df=excluded,
            stats=stats,
        )

    # ------------------------------------------------------------------
    def _validate(self, df: pd.DataFrame) -> None:
        for col in (self.text_column, self.label_column):
            if col not in df.columns:
                raise ValueError(
                    f"Coluna obrigatória '{col}' ausente. Colunas: {list(df.columns)}"
                )
        if self.id_column not in df.columns:
            logger.warning(
                f"Coluna de id '{self.id_column}' ausente — relatório sem rastreio por id."
            )

    def _split_unlabeled(self, df: pd.DataFrame):
        label = df[self.label_column]
        invalid_mask = label.isna()
        if self.drop_invalid:
            invalid_mask = invalid_mask | (label == self.invalid_label)

        excluded = df[invalid_mask].copy()
        labeled = df[~invalid_mask].copy().reset_index(drop=True)
        return labeled, excluded

    def _annotate_removal_reason(self, labeled, removed, selector):
        reason = np.array(["kept"] * len(labeled), dtype=object)
        reason[getattr(selector, "_idx_redundant", [])] = "redundant"
        reason[getattr(selector, "_idx_noise", [])] = "noise"

        removed = removed.copy()
        removed["removal_reason"] = reason[removed.index.to_numpy()]
        return removed

    # ------------------------------------------------------------------
    def _build_stats(self, n_total, labeled, kept, removed, excluded, selector, encoder) -> dict:
        return {
            "method": self.method,
            "total_instances": int(n_total),
            "labeled_instances": int(len(labeled)),
            "excluded_instances": int(len(excluded)),
            "kept_instances": int(len(kept)),
            "removed_instances": int(len(removed)),
            "removed_redundant": int(len(getattr(selector, "_idx_redundant", []))),
            "removed_noise": int(len(getattr(selector, "_idx_noise", []))),
            # Reduction relative to the labeled instances (bio-is definition).
            "reduction_rate": float(getattr(selector, "reduction_", 0.0)),
            "n_classes": int(len(encoder.classes_)) if encoder is not None else 0,
            "weak_classifier": "LogisticRegression",
            "weak_classifier_accuracy": getattr(selector, "weak_clf_accuracy", None),
            "weak_classifier_f1_macro": getattr(selector, "weak_clf_f1_macro", None),
            "beta": getattr(selector, "beta", None),
            "theta": getattr(selector, "theta", None),
            "random_state": self.random_state,
        }

    def _log_stats(self, stats: dict) -> None:
        logger.success("Filtragem por seleção de instâncias concluída:")
        logger.info(f"  Total: {stats['total_instances']}")
        logger.info(f"  Rotuladas: {stats['labeled_instances']} | Excluídas: {stats['excluded_instances']}")
        logger.info(f"  Mantidas: {stats['kept_instances']} | Removidas: {stats['removed_instances']}")
        logger.info(f"    • Redundantes: {stats['removed_redundant']}")
        logger.info(f"    • Ruidosas:    {stats['removed_noise']}")
        logger.info(f"  Redução (sobre rotuladas): {stats['reduction_rate']:.2%}")
        if stats.get("weak_classifier_accuracy") is not None:
            logger.info(
                f"  Classificador fraco (LR) — acurácia: {stats['weak_classifier_accuracy']:.2%}"
                f" | F1-macro: {stats['weak_classifier_f1_macro']:.4f}"
            )


def save_filter_result(result: FilterResult, output_dir) -> None:
    """
    Saves the artifacts of a filtering run to ``output_dir``:

        dataset_filtrado.csv             kept instances
        instancias_removidas.csv         removed (+ `removal_reason`), if any
        instancias_excluidas.csv         no label / invalid, if any
        instance_selection_report.json   filtering metrics

    Reused both by the dedicated pipeline and by the inline filtering of
    fine-tuning, ensuring the same output format.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result.filtered_df.to_csv(
        output_dir / "dataset_filtrado.csv", index=False, encoding="utf-8"
    )
    if len(result.removed_df):
        result.removed_df.to_csv(
            output_dir / "instancias_removidas.csv", index=False, encoding="utf-8"
        )
    if len(result.excluded_df):
        result.excluded_df.to_csv(
            output_dir / "instancias_excluidas.csv", index=False, encoding="utf-8"
        )

    with open(output_dir / "instance_selection_report.json", "w", encoding="utf-8") as f:
        json.dump(result.stats, f, indent=4, ensure_ascii=False)

    logger.success(f"Artefatos da filtragem salvos em: {output_dir}")

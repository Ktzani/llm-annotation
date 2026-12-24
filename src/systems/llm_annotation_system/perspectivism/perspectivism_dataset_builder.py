"""
Construction of the PERSPECTIVISM dataset for fine-tuning.

Perspectivism: instead of training on the aggregated majority vote
(`resolved_annotation`), we train on each LLM annotation separately.
For the same text N rows are generated (one per LLM), which may have different
labels — preserving the disagreement between annotators instead of
collapsing it into a single consensus label.

The input is `annotations.csv` (raw annotations), which carries each LLM's
disaggregated votes in the `<model>_consensus` columns — independent of the
aggregated consensus. This class explodes those columns into long format and saves the
result to a `perspectivismo/` folder.
"""

from pathlib import Path
from typing import List, Sequence

import pandas as pd
from loguru import logger

from src.utils.get_text_id_from_text import get_text_id_from_text
from src.utils.data_loader import add_label_description


class PerspectivismDatasetBuilder:
    """
    Builds the perspectivism dataset (long format) from the full annotated
    CSV.

    Each `<model>_consensus` column represents that LLM's final label for the
    text. The builder generates one row per (text, LLM) pair, producing a dataset
    with the columns:

        text_id, text, label, llm, label_description

    Parameters
    ----------
    dataset_name:
        Dataset name (used to map `label` -> `label_description`).
    label_suffix:
        Suffix of the columns that carry each LLM's label. Default
        `"_consensus"` (each LLM's internal consensus across its repetitions).
    exclude_labels:
        Labels to drop row by row (e.g. `-1` for invalid annotations).
        Unlike the aggregated mode, here we drop only the row of the invalid
        LLM — the other perspectives of the same text are preserved.
    """

    def __init__(
        self,
        dataset_name: str,
        label_suffix: str = "_consensus",
        exclude_labels: Sequence[int] = (-1,),
    ):
        self.dataset_name = dataset_name
        self.label_suffix = label_suffix
        self.exclude_labels = list(exclude_labels)

    def detect_llm_label_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Detects the per-LLM label columns (`<model>_consensus`).

        Considers only columns that end in `label_suffix` and that have the
        matching score column (`<model>_consensus_score`), avoiding
        false positives such as the global aggregated column `consensus_score`.
        """
        candidates = []
        for col in df.columns:
            if not col.endswith(self.label_suffix):
                continue
            llm = col[: -len(self.label_suffix)]
            if not llm:
                continue
            # Safety heuristic: the per-LLM score column comes with the label.
            if f"{col}_score" in df.columns:
                candidates.append(col)

        if not candidates:
            raise ValueError(
                f"Nenhuma coluna de rótulo por LLM (sufixo '{self.label_suffix}') "
                f"encontrada no dataset anotado. Colunas disponíveis: {list(df.columns)}"
            )

        logger.info(
            f"Perspectivismo: {len(candidates)} LLM(s) detectada(s): "
            f"{[c[:-len(self.label_suffix)] for c in candidates]}"
        )
        return candidates

    def build(self, df_full: pd.DataFrame) -> pd.DataFrame:
        """Generates the long dataset (one row per text/LLM pair)."""
        llm_cols = self.detect_llm_label_columns(df_full)

        frames = []
        for col in llm_cols:
            llm = col[: -len(self.label_suffix)]
            sub = df_full[["text", col]].rename(columns={col: "label"}).copy()
            sub["llm"] = llm
            frames.append(sub)

        long_df = pd.concat(frames, ignore_index=True)

        # Normalizes text and canonical key (same as the alignment with the HF splits)
        long_df["text"] = long_df["text"].astype(str).str.strip()
        long_df["text_id"] = long_df["text"].apply(get_text_id_from_text)

        # Labels: coerces to integer and drops NaN / invalid ones row by row
        long_df["label"] = pd.to_numeric(long_df["label"], errors="coerce")
        before = len(long_df)
        long_df = long_df.dropna(subset=["label"]).reset_index(drop=True)
        long_df["label"] = long_df["label"].astype(int)
        long_df = long_df[~long_df["label"].isin(self.exclude_labels)].reset_index(drop=True)
        removed = before - len(long_df)
        if removed:
            logger.info(f"Perspectivismo: {removed} linha(s) removida(s) (rótulo NaN/inválido).")

        long_df = add_label_description(long_df, dataset_name=self.dataset_name)

        long_df = long_df[["text_id", "text", "label", "llm", "label_description"]]

        logger.info(
            f"Perspectivismo: {long_df['text_id'].nunique()} textos -> {len(long_df)} linhas "
            f"({len(llm_cols)} perspectivas por texto)."
        )
        return long_df

    #: Name of the file saved inside the perspectivism folder.
    FILE_NAME = "dataset_perspectivismo.csv"

    @classmethod
    def output_path(cls, output_dir: Path) -> Path:
        """Canonical path of the saved perspectivism dataset."""
        return Path(output_dir) / cls.FILE_NAME

    def build_and_save(self, df_full: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
        """Generates the long dataset and persists it to `output_dir/dataset_perspectivismo.csv`."""
        long_df = self.build(df_full)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_path(output_dir)
        long_df.to_csv(output_path, index=False)
        logger.success(f"Dataset de perspectivismo salvo em: {output_path}")

        return long_df

    def load_or_build(
        self,
        df_full: pd.DataFrame,
        output_dir: Path,
        force: bool = False,
    ) -> pd.DataFrame:
        """
        Reuses the already saved perspectivism dataset, if it exists; otherwise,
        generates and saves it from `df_full`.

        Allows generating the dataset only once (e.g. via `run_perspectivism.py`)
        and reusing it in the fine-tuning without redoing the operation. With `force=True`,
        regenerates even if the file already exists.
        """
        output_path = self.output_path(output_dir)

        if output_path.exists() and not force:
            long_df = pd.read_csv(output_path)
            logger.info(
                f"Perspectivismo: dataset existente reutilizado "
                f"({len(long_df)} linhas): {output_path}"
            )
            return long_df

        return self.build_and_save(df_full, output_dir)

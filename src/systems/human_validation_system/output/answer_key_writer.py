"""
Answer Key Writer - Generates the internal answer key of each round
"""
from pathlib import Path
from typing import Dict, List

import pandas as pd
from loguru import logger


class AnswerKeyWriter:
    """
    Generates the answer key that links id_anonimo to the original document and the labels.

    Responsibilities:
    - Build the answer key columns from the already ordered round
    - Show the LLM and consolidated labels by class name (same vocabulary
      as the spreadsheets); rotulo_referencia keeps the numeric code
    """

    COLUMNS = [
        "id_anonimo", "id_original", "grupo", "classe_referencia", "rotulo_referencia",
        "anotacao_llm_1", "anotacao_llm_2", "anotacao_llm_3", "rotulo_consolidado",
    ]
    FILE_NAME = "gabarito.csv"

    def __init__(
        self,
        label_names: Dict[int, str],
        llm_columns: List[str],
        reference_column: str = "ground_truth",
        consolidated_column: str = "resolved_annotation",
    ):
        self.label_names = label_names
        self.llm_columns = llm_columns
        self.reference_column = reference_column
        self.consolidated_column = consolidated_column
        logger.debug("AnswerKeyWriter inicializado")

    def build(self, sample: pd.DataFrame) -> pd.DataFrame:
        """Answer key in the same order as the spreadsheet (`sample` already ordered and with id_anonimo)."""
        key = pd.DataFrame({
            "id_anonimo": sample["id_anonimo"].values,
            "id_original": sample["text_id"].values,
            "grupo": sample["grupo"].values,
            "classe_referencia": sample[self.reference_column].map(self.label_names).values,
            "rotulo_referencia": sample[self.reference_column].values,
        })
        for i, col in enumerate(self.llm_columns, start=1):
            key[f"anotacao_llm_{i}"] = sample[col].map(self.label_names).values
        key["rotulo_consolidado"] = sample[self.consolidated_column].map(self.label_names).values
        return key[self.COLUMNS]

    def write(self, sample: pd.DataFrame, output_dir: Path) -> Path:
        path = Path(output_dir) / self.FILE_NAME
        self.build(sample).to_csv(path, index=False)
        logger.success(f"Gabarito salvo: {path}")
        return path

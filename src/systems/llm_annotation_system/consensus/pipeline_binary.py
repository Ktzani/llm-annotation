"""
Binary annotation consensus pipeline: the existing ConsensusPipeline over the (text, class) items
"""

from pathlib import Path

import pandas as pd
from loguru import logger

from src.utils.get_latest_results_date import get_latest_results_date
from src.systems.llm_annotation_system.consensus.pipeline import ConsensusConfig, ConsensusPipeline
from src.systems.llm_annotation_system.binary_annotation.binary_llm_annotator import BinaryLLMAnnotator
from src.systems.llm_annotation_system.binary_annotation.binary_labels_builder import BinaryLabelsBuilder


class BinaryConsensusPipeline:
    """
    Consensus of a binary annotation run
    Responsibilities: point the ConsensusPipeline at binary/<date> and build the consensus spreadsheet (binary_labels.csv)
    """

    LABELS_FILE = "binary_labels.csv"
    MODEL_LABELS_PATTERN = "binary_labels_*.csv"

    def __init__(self, config: ConsensusConfig):
        config.specific_date = self._binary_date(config)
        self.consensus = ConsensusPipeline(config)
        self.labels_builder = BinaryLabelsBuilder()
        logger.success(f"✓ Consenso binário em: {self.consensus.results_dataset_path}")

    @staticmethod
    def _binary_date(config: ConsensusConfig) -> str:
        """Binary run folder: binary/<date>; 'latest' is the most recent one inside binary/"""
        subdir = BinaryLLMAnnotator.RESULTS_SUBDIR
        date = config.specific_date
        if date.startswith(f"{subdir}/"):
            return date
        if date == "latest":
            date = get_latest_results_date(str(Path(config.results_dir) / config.dataset_name), subdir)
        return f"{subdir}/{date}"

    @property
    def labels_path(self) -> Path:
        return self.consensus.results_dataset_path / self.LABELS_FILE

    def _dataset_rows(self) -> pd.DataFrame:
        """Dataset rows (keep_columns + text_id) taken from a model's spreadsheet: same rows, same order"""
        model_sheet = sorted(self.consensus.results_dataset_path.glob(self.MODEL_LABELS_PATTERN))[0]
        columns = pd.read_csv(model_sheet, nrows=0).columns.tolist()
        return pd.read_csv(model_sheet, usecols=columns[:columns.index("text_id") + 1])

    def run(self) -> dict:
        """Runs the existing consensus (one item per text × class) and saves the consensus as a text × class spreadsheet"""
        result = self.consensus.run()

        df_labels = self.labels_builder.labels_by_text(result["df_with_consensus"], column="resolved_annotation")
        self.labels_builder.expand_to_rows(df_labels, self._dataset_rows()).to_csv(self.labels_path, index=False)
        logger.success(f"✓ Planilha do consenso salva em: {self.labels_path}")

        return result

"""
Pipeline that generates the PERSPECTIVISM dataset.

Generates the perspectivism dataset (one row per LLM annotation) from an
experiment's `annotations.csv` (raw annotations with the per-LLM votes in the
`<model>_consensus` columns), independently of the aggregated consensus and of the
fine-tuning. This way the dataset can be materialized only once and reused
by the fine-tuning (which skips the generation if the file already exists).

Output structure (in ``<results>/<dataset>/<date>/perspectivismo/``):
    dataset_perspectivismo.csv   Long dataset: text_id, text, label, llm, label_description
"""
from pathlib import Path

import pandas as pd
from loguru import logger

from src.utils.get_latest_results_date import get_latest_results_date
from src.systems.llm_annotation_system.perspectivism.perspectivism_dataset_builder import PerspectivismDatasetBuilder

DEFAULT_RESULTS_DIR = "C:\\Users\\gabri\\Documents\\GitHub\\llm-annotation\\data\\results"


class PerspectivismConfig:
    """Settings for generating the perspectivism dataset."""

    def __init__(
        self,
        dataset_name: str = "movie_review",
        results_dir: str = DEFAULT_RESULTS_DIR,
        specific_date: str = "latest",
        label_suffix: str = "_consensus",
        force: bool = False,
    ):
        self.dataset_name = dataset_name
        self.results_dir = results_dir
        self.specific_date = specific_date
        # Suffix of the per-LLM label columns (e.g. `<model>_consensus`).
        self.label_suffix = label_suffix
        # Regenerates even if the dataset already exists.
        self.force = force


class PerspectivismPipeline:
    """Main pipeline that generates the perspectivism dataset."""

    def __init__(self, config: PerspectivismConfig):
        self.config = config
        self.results_dataset_path = self._get_results_path()
        self.output_dir = self.results_dataset_path / "perspectivismo"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.success(f"✓ Setup completo — saída em: {self.output_dir}")

    def _get_results_path(self) -> Path:
        date = self.config.specific_date
        if date == "latest":
            date = get_latest_results_date(self.config.results_dir, self.config.dataset_name)
        return Path(self.config.results_dir) / self.config.dataset_name / date

    def load_annotated_data(self) -> pd.DataFrame:
        path = self.results_dataset_path / "annotations.csv"
        if not path.exists():
            raise FileNotFoundError(f"Anotações não encontradas: {path}")

        df = pd.read_csv(path)
        logger.info(f"Carregado: {len(df)} instâncias de {path}")
        return df

    def run(self) -> pd.DataFrame:
        logger.info("=" * 60)
        logger.info(f"Perspectivismo — {self.config.dataset_name}")
        logger.info("=" * 60)

        builder = PerspectivismDatasetBuilder(
            dataset_name=self.config.dataset_name,
            label_suffix=self.config.label_suffix,
        )

        output_path = builder.output_path(self.output_dir)

        # Avoids loading the full CSV if there is already a materialized dataset.
        if output_path.exists() and not self.config.force:
            df = pd.read_csv(output_path)
            logger.info(
                f"Perspectivismo: dataset existente reutilizado "
                f"({len(df)} linhas): {output_path}"
            )
            return df

        df_full = self.load_annotated_data()
        return builder.build_and_save(df_full, self.output_dir)

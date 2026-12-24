"""
Instance Selection filtering pipeline (biO-IS).

Loads the annotated dataset (LLM consensus) of an experiment, applies the
filtering of redundant and noisy instances and saves the filtered set,
ready for supervised fine-tuning.

Each parameter combination is saved in its own folder
(``<results>/<dataset>/<date>/instance_selection/<method>_<params>_seed<N>/``):
    dataset_filtrado.csv             Clean set (kept instances)
    instancias_removidas.csv         Removed, with the `removal_reason` column
    instancias_excluidas.csv         No consensus / invalid label (if any)
    instance_selection_report.json   Filtering metrics
"""
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from loguru import logger

from src.config.instance_selection import DEFAULT_IS_METHOD, RANDOM_STATE
from src.systems.instance_selection_system.filtering.annotation_filter import (
    AnnotationFilter,
    FilterResult,
)
from src.systems.instance_selection_system.filtering.selection_store import InstanceSelectionStore
from src.utils.get_latest_results_date import get_latest_results_date
from src.utils.get_text_id_from_text import get_text_id_from_text

DEFAULT_RESULTS_DIR = "C:\\Users\\gabri\\Documents\\GitHub\\llm-annotation\\data\\results"


class InstanceSelectionConfig:
    """Instance selection experiment settings."""

    def __init__(
        self,
        dataset_name: str = "books",
        results_dir: str = DEFAULT_RESULTS_DIR,
        specific_date: str = "latest",
        method: str = DEFAULT_IS_METHOD,
        params: dict = None,
        random_state: int = RANDOM_STATE,
    ):
        self.dataset_name = dataset_name
        self.results_dir = results_dir
        self.specific_date = specific_date
        self.method = method
        # Parameters specific to the IS method (e.g. {"beta": .., "theta": ..}).
        self.params = params
        self.random_state = random_state


class InstanceSelectionPipeline:
    """Main instance selection filtering pipeline."""

    def __init__(self, config: InstanceSelectionConfig):
        self.config = config
        self.results_dataset_path = self._get_results_path()
        self.output_dir = self.results_dataset_path / "instance_selection"
        self.store = self.store_for(config.params)
        logger.success(f"✓ Setup completo — saída em: {self.store.run_dir}")

    def _get_results_path(self) -> Path:
        date = self.config.specific_date
        if date == "latest":
            date = get_latest_results_date(self.config.results_dir, self.config.dataset_name)
        return Path(self.config.results_dir) / self.config.dataset_name / date

    def store_for(self, params: Dict[str, Any]) -> InstanceSelectionStore:
        """Versioned selection folder for a set of params"""
        return InstanceSelectionStore(
            base_dir=self.output_dir,
            method=self.config.method,
            params=params,
            random_state=self.config.random_state,
        )

    def load_annotated_data(self) -> pd.DataFrame:
        """Consensus without the problematic cases — the same set fine-tuning trains on"""
        path = self.results_dataset_path / "consensus" / "dataset_consenso.csv"
        if not path.exists():
            raise FileNotFoundError(f"Dataset de consenso não encontrado: {path}")

        df = pd.read_csv(path)
        logger.info(f"Carregado: {len(df)} instâncias de {path}")

        problematic_path = self.results_dataset_path / "consensus" / "problematic_cases.csv"
        if problematic_path.exists():
            problematic_ids = set(pd.read_csv(problematic_path)["text_id"])
            df = df[~df["text"].apply(get_text_id_from_text).isin(problematic_ids)].reset_index(drop=True)
            logger.info(f"Sem casos problemáticos: {len(df)} instâncias")
        return df

    def _filter_and_save(self, df: pd.DataFrame, store: InstanceSelectionStore) -> FilterResult:
        annotation_filter = AnnotationFilter(
            method=self.config.method,
            random_state=self.config.random_state,
            **store.params,
        )
        result = annotation_filter.filter(df)
        store.save(result)
        return result

    def run(self) -> FilterResult:
        logger.info("=" * 60)
        logger.info(f"Seleção de instâncias [{self.config.method}] — {self.config.dataset_name}")
        logger.info("=" * 60)

        return self._filter_and_save(self.load_annotated_data(), self.store)

    def load_or_run(self) -> pd.DataFrame:
        """Selected instances: reuses the selection saved with these params or runs and saves it"""
        if self.store.exists():
            logger.info(f"Seleção reutilizada: {self.store.run_dir.name}")
            return self.store.load_filtered()
        return self.run().filtered_df

    def sweep(self, param: str, values: List[float]) -> pd.DataFrame:
        """Varies one parameter (others fixed in the config) and summarizes the retention of each selection"""
        df = self.load_annotated_data()
        rows = []

        for value in values:
            store = self.store_for({**(self.config.params or {}), param: value})
            if not store.exists():
                self._filter_and_save(df, store)
            rows.append(self._sweep_row(store))

        summary = pd.DataFrame(rows)
        summary_path = self.output_dir / f"sweep_{param}.csv"
        summary.to_csv(summary_path, index=False, encoding="utf-8")
        logger.success(f"Sweep salvo em: {summary_path}")
        return summary

    def _sweep_row(self, store: InstanceSelectionStore) -> Dict[str, Any]:
        stats = store.load_report()
        labeled = stats["labeled_instances"]
        beta = stats.get("beta")
        return {
            "dataset": self.config.dataset_name,
            "annotation": self.results_dataset_path.name,
            **store.params,
            "labeled_instances": labeled,
            "kept_instances": stats["kept_instances"],
            "retention": stats["kept_instances"] / labeled if labeled else None,
            "removed_redundant": stats["removed_redundant"],
            "removed_noise": stats["removed_noise"],
            # biO-IS only removes as redundant what the weak classifier gets right: above that, beta saturates
            "beta_saturated": beta is not None and int(labeled * beta) > stats["removed_redundant"],
            "weak_classifier_accuracy": stats["weak_classifier_accuracy"],
            "selection_dir": store.run_dir.name,
        }

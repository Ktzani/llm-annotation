"""
Pipeline that applies the CONSENSUS between LLMs.

Applies the consensus to an experiment's annotations (`annotations.csv`),
independently of the analysis notebooks. Gathers what used to be
scattered across the consensus analysis notebook:

    1. Computes the consensus (`ConsensusCalculator` / `ConsensusEvaluator`).
    2. Generates the agreement report (pairwise / Cohen / Fleiss) and the problematic
       cases in `<results>/<dataset>/<date>/consensus/`.
    3. (Optional) Validates the final consensus against the ground truth.
    4. Exports the consensus dataset to
       `<results>/<dataset>/<date>/consensus/dataset_consenso.csv` and the other
       consolidated artifacts to `<results>/<dataset>/<date>/summary/`:
           consensus/dataset_consenso.csv   Dataset with consensus (resolved_annotation), without problematic cases
           summary/alta_confianca.csv       Subset with score >= threshold
           summary/necessita_revisao.csv    Subset with score < threshold
           summary/sumario_experimento.json Summary metrics

IMPORTANT: the report and the summary reflect ALL annotations (including
invalid/`-1` and problematic instances), which must be identified and
reported. The `dataset_consenso.csv`, on the other hand, excludes the problematic cases (tie
between the votes, e.g. 1x1x1): without a majority vote the `resolved_annotation` would
be just an arbitrary tie-break, so they are only reported in
`problematic_cases.csv`. The other filters (e.g. `-1`, IS) happen downstream.

The plotting part (calibration, ECE/BBS, heatmaps) stays in a notebook for
later analysis — this pipeline only materializes the data artifacts.
"""
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd
from loguru import logger

from src.utils.get_latest_results_date import get_latest_results_date
from src.systems.llm_annotation_system.consensus.consensus_calculator import ConsensusCalculator
from src.systems.llm_annotation_system.consensus.consensus_evaluator import ConsensusEvaluator

DEFAULT_RESULTS_DIR = "C:\\Users\\gabri\\Documents\\GitHub\\llm-annotation\\data\\results"


class ConsensusConfig:
    """Settings for applying the consensus."""

    def __init__(
        self,
        dataset_name: str = "movie_review",
        results_dir: str = DEFAULT_RESULTS_DIR,
        specific_date: str = "latest",
        consensus_threshold: float = 0.8,
        consensus_strategy: str = "majority_vote",
        categories: Optional[List[int]] = None,
    ):
        self.dataset_name = dataset_name
        self.results_dir = results_dir
        self.specific_date = specific_date
        self.consensus_threshold = consensus_threshold
        self.consensus_strategy = consensus_strategy
        # Valid categories; if None, they are derived from the data itself.
        self.categories = categories


class ConsensusPipeline:
    """Main pipeline for applying the consensus."""

    #: Name of the consensus dataset, saved inside the `consensus/` folder.
    DATASET_FILENAME = "dataset_consenso.csv"

    @classmethod
    def dataset_path(cls, results_dataset_path: Path) -> Path:
        """Canonical path of the consensus dataset (`consensus/dataset_consenso.csv`)."""
        return Path(results_dataset_path) / "consensus" / cls.DATASET_FILENAME

    def __init__(self, config: ConsensusConfig):
        self.config = config
        self.results_dataset_path = self._get_results_path()
        self.summary_dir = self.results_dataset_path / "summary"
        self.summary_dir.mkdir(parents=True, exist_ok=True)
        logger.success(f"✓ Setup completo — saída em: {self.results_dataset_path}")

    def _get_results_path(self) -> Path:
        date = self.config.specific_date
        if date == "latest":
            date = get_latest_results_date(self.config.results_dir, self.config.dataset_name)
        return Path(self.config.results_dir) / self.config.dataset_name / date

    # -------------------------------------------------------------------------
    # LOADING
    # -------------------------------------------------------------------------
    def load_annotations(self) -> pd.DataFrame:
        path = self.results_dataset_path / "annotations.csv"
        if not path.exists():
            raise FileNotFoundError(f"Anotações não encontradas: {path}")

        df = pd.read_csv(path)
        before = len(df)
        df = df.drop_duplicates(subset=["text_id"]).reset_index(drop=True)
        if before != len(df):
            logger.info(f"Removidas {before - len(df)} duplicatas por text_id.")

        logger.info(f"Carregado: {len(df)} anotações de {path}")
        return df

    def _resolve_categories(
        self,
        df: pd.DataFrame,
        consensus_cols: List[str],
    ) -> List[int]:
        """Sets the valid categories (explicit config or derived from the data)."""
        if self.config.categories is not None:
            return list(self.config.categories)

        labels = set()
        for col in consensus_cols:
            labels.update(pd.to_numeric(df[col], errors="coerce").dropna().tolist())
        if "ground_truth" in df.columns:
            labels.update(pd.to_numeric(df["ground_truth"], errors="coerce").dropna().tolist())

        labels.discard(-1)
        categories = sorted(int(v) for v in labels)
        logger.info(f"Categorias derivadas dos dados: {categories}")
        return categories

    # -------------------------------------------------------------------------
    # EXPORT
    # -------------------------------------------------------------------------
    def _drop_problematic(self, df: pd.DataFrame) -> pd.DataFrame:
        """Consensus dataset without the problematic cases (no majority vote)."""
        dataset = df[~df["is_problematic"]].reset_index(drop=True)
        logger.info(
            f"Casos problemáticos fora do {self.DATASET_FILENAME}: {len(df) - len(dataset)} "
            f"(reportados em problematic_cases.csv)"
        )
        return dataset

    def _export(
        self,
        df: pd.DataFrame,
        df_dataset: pd.DataFrame,
        report: dict,
        categories: List[int],
        models: List[str],
        cls_report: Optional[dict],
    ) -> None:
        consensus_dataset_path = self.dataset_path(self.results_dataset_path)
        consensus_dataset_path.parent.mkdir(parents=True, exist_ok=True)
        df_dataset.to_csv(consensus_dataset_path, index=False)
        logger.info(f"✓ {consensus_dataset_path.name}: {len(df_dataset)} registros")

        thr = self.config.consensus_threshold
        high_conf = df[df["consensus_score"] >= thr]
        high_conf.to_csv(self.summary_dir / "alta_confianca.csv", index=False)
        logger.info(f"✓ alta_confianca.csv: {len(high_conf)} registros")

        low_conf = df[df["consensus_score"] < thr]
        low_conf.to_csv(self.summary_dir / "necessita_revisao.csv", index=False)
        logger.info(f"✓ necessita_revisao.csv: {len(low_conf)} registros")

        summary = {
            "dataset": {
                "name": self.config.dataset_name,
                "total_texts": int(len(df)),
                "categories": categories,
                "has_ground_truth": "ground_truth" in df.columns,
            },
            "config": {
                "models": models,
                "total_models": len(models),
                "consensus_threshold": thr,
                "consensus_strategy": self.config.consensus_strategy,
            },
            "results": {
                "consensus_mean": float(df["consensus_score"].mean()),
                "consensus_median": float(df["consensus_score"].median()),
                "high_consensus": int((df["consensus_level"] == "high").sum()),
                "medium_consensus": int((df["consensus_level"] == "medium").sum()),
                "low_consensus": int((df["consensus_level"] == "low").sum()),
            },
            "metrics": {
                "fleiss_kappa": float(report["fleiss_kappa"]),
                "fleiss_interpretation": report["fleiss_interpretation"],
            },
        }
        if cls_report is not None:
            summary["validation"] = {"classification_report": cls_report}

        with open(self.summary_dir / "sumario_experimento.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.success("✓ Resultados exportados com sucesso!")

    # -------------------------------------------------------------------------
    # ORCHESTRATION
    # -------------------------------------------------------------------------
    def run(self) -> dict:
        logger.info("=" * 60)
        logger.info(f"Aplicação de consenso — {self.config.dataset_name}")
        logger.info("=" * 60)

        df_annotations = self.load_annotations()

        calculator = ConsensusCalculator(
            consensus_threshold=self.config.consensus_threshold,
            default_strategy=self.config.consensus_strategy,
        )

        consensus_cols = calculator._extract_consensus_columns(df_annotations)
        models = [col.replace("_consensus", "") for col in consensus_cols]
        categories = self._resolve_categories(df_annotations, consensus_cols)

        evaluator = ConsensusEvaluator(
            categories=categories,
            calculator=calculator,
            output_dir=self.results_dataset_path,
        )

        # 1. Consensus over ALL annotations — WITHOUT filtering. The summary and the
        #    report must reflect the full dataset (including the invalid/problematic
        #    cases). The filtering (-1, problematic, IS) is done
        #    downstream, in the fine-tuning. Index reset for the positional
        #    computation of Fleiss' Kappa.
        df = evaluator.compute_consensus(df_annotations).reset_index(drop=True)

        # 2. Agreement report over the full df → identifies and saves
        #    the problematic cases (consensus/problematic_cases.csv).
        report = evaluator.generate_consensus_report(df=df)

        # 3. Validation against the ground truth (optional). Here we DO filter the
        #    invalid ones (resolved_annotation == -1): they are not a real class
        #    and would pollute the metrics (accuracy / classification_report). The
        #    filtering is applied ONLY in the validation — the report and the export
        #    stay on the full df.
        cls_report = None
        if "ground_truth" in df.columns and df["ground_truth"].notna().any():
            df_valid = df[df["resolved_annotation"] != -1]
            _, cls_report, _ = evaluator.evaluate_ground_truth(df_valid)

        # 4. Export: dataset without problematic cases; summary over the full df.
        df_dataset = self._drop_problematic(df)
        self._export(df, df_dataset, report, categories, models, cls_report)

        return {
            "df_with_consensus": df_dataset,
            "df_full": df,
            "report": report,
            "categories": categories,
            "models": models,
        }

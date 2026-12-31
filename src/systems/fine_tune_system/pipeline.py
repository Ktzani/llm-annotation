"""
Controlled fine-tuning of RoBERTa (GT vs LLM Consensus)

This script fine-tunes RoBERTa models comparing results
between the ground truth and the consensus of LLM annotations.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Union
import json
from functools import cached_property

import pandas as pd
from datasets import Dataset
from loguru import logger
from transformers import TrainingArguments


# Logger configuration
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    level="INFO"
)

# Project imports

from src.utils.data_loader import load_hf_dataset_as_dataframe, add_label_description
from src.utils.get_text_id_from_text import get_text_id_from_text
from src.systems.fine_tune_system.fine_tune.supervised_fine_tuner import SupervisedFineTuner
from src.systems.fine_tune_system.fine_tune.fine_tune_factory import FineTunerFactory
from src.systems.llm_annotation_system.perspectivism.pipeline import PerspectivismConfig, PerspectivismPipeline
from src.systems.llm_annotation_system.perspectivism.perspectivism_dataset_builder import PerspectivismDatasetBuilder
from src.systems.llm_annotation_system.soft_labels.soft_label_dataset_builder import SoftLabelDatasetBuilder
from src.systems.llm_annotation_system.soft_labels.control_target_builder import (
    LabelSmoothingTargetBuilder,
    PermutedMinorityTargetBuilder,
    RestrictedPermutedMinorityTargetBuilder,
    ShuffledMinorityTargetBuilder,
)
from src.systems.llm_annotation_system.consensus.pipeline import ConsensusConfig, ConsensusPipeline

from src.systems.fine_tune_system.core.hf_tokenizer import HFTokenizer
from src.systems.fine_tune_system.core.model_factory import ModelFactory
from src.systems.fine_tune_system.core.run_versioner import FineTuningRunVersioner
from src.systems.fine_tune_system.core.run_exporter import RunExporter

from src.systems.fine_tune_system.training.trainer_builder import SoftLabelTrainerBuilder, TrainerBuilder
from src.systems.fine_tune_system.training.calibration_by_agreement import CalibrationByAgreement
from src.systems.fine_tune_system.training.metrics import MetricsComputer
from src.systems.fine_tune_system.training.label_schema import LabelSchema
from src.systems.fine_tune_system.training.splits_aligner import CVSplitAligner
from src.systems.fine_tune_system.training.cross_validator import CrossValidator
from src.systems.fine_tune_system.training.disk_space_guard import DiskSpaceGuard


from src.utils.get_latest_results_date import get_latest_results_date
from src.utils.clean_checkpoints import clean_checkpoints
from src.api.schemas.annotation_experiment.dataset import DatasetConfig
from src.api.schemas.fine_tuning.fine_tuning import FineTuningRequest
from src.systems.instance_selection_system.pipeline import InstanceSelectionConfig, InstanceSelectionPipeline



class FineTuningConfig:
    """
    Fine-tuning experiment settings.

    The `experiment_config` parameter accepts two input forms, chosen
    according to the execution context (same pattern as `AnnotationConfig`):

    1) **Path to JSON** (`str`): used in CLI/script runs. The file
       is read and validated as `FineTuningRequest`.

       Example:
           config = FineTuningConfig(
               experiment_config="src/api/experiments/fine_tuning/local_job.json",
           )

    2) **`FineTuningRequest` object**: used when the request has already been built
       in memory — typically by the API (FastAPI) after validating the payload.

       Example:
           config = FineTuningConfig(experiment_config=request)

    In both cases `_apply_experiment` populates the same attributes, so the
    `FineTuningPipeline` behaves identically regardless of the source.
    """

    def __init__(
        self,
        experiment_config: Optional[Union[str, FineTuningRequest]] = None,
    ):
        self.experiment_config_path = experiment_config if isinstance(experiment_config, str) else None

        if isinstance(experiment_config, FineTuningRequest):
            self._apply_experiment(experiment_config)
        elif isinstance(experiment_config, str):
            self._load_from_experiment(experiment_config)

    def _load_from_experiment(self, config_path: str) -> None:
        """Loads the settings from a JSON experiment file."""
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        req = FineTuningRequest(**config_dict)
        self._apply_experiment(req)
        logger.info(f"Configurações carregadas de: {config_path}")

    def _apply_experiment(self, req: FineTuningRequest) -> None:
        # Dataset
        self.dataset_name = req.dataset.dataset_name
        self.cache_dir = req.dataset.cache_dir
        self.results_dir = Path(req.dataset.results_dir)
        self.specific_date = req.dataset.specific_date
        # Model / run
        self.request = req
        self.model_name = req.model_name
        self.run_name = req.run_name
        self.resume_from = req.resume_from
        self.export_dir = req.export_dir
        self.run_type = req.run_type
        self.training_mode = req.training_mode
        self.max_parallel_folds = req.max_parallel_folds
        # Hyperparameters
        self.learning_rate = req.hyperparams.learning_rate
        self.num_epochs = req.hyperparams.num_epochs
        self.train_batch_size = req.hyperparams.train_batch_size
        self.eval_batch_size = req.hyperparams.eval_batch_size
        self.weight_decay = req.hyperparams.weight_decay
        self.max_length = req.hyperparams.max_length
        self.seed = req.hyperparams.seed
        # Instance selection (biO-IS)
        self.use_instance_selection = req.instance_selection.enabled
        self.is_method = req.instance_selection.method
        self.is_params = req.instance_selection.params
        self.is_sweep = req.instance_selection.sweep if self.use_instance_selection else None
        logger.info(
            f"Configurações aplicadas: {self.dataset_name} | model={self.model_name} | run_type={self.run_type} | training_mode={self.training_mode} | IS={self.use_instance_selection} ({self.is_method})"
        )

class FineTuningPipeline:
    """Main fine-tuning pipeline"""

    # Training regimes (RQ6): majority, replicated majority, perspectivist, soft labels and controls (label smoothing, shuffled minority, permuted minority, restricted permuted minority)
    REPLICATION_FACTOR = 3  # replicated majority: one copy per annotator LLM
    DUPLICATE_ID_MODES = {"aggregated_replicated", "perspectivism"}
    CONTROL_MODES = {"label_smoothing", "shuffled_minority"}  # differ from soft_labels only on 2x1 texts
    FOLD_CONTROL_MODES = {"permuted_minority", "restricted_permuted_minority"}  # control applied to each fold's training set (2x1 only)
    SOFT_TARGET_MODES = {"soft_labels", *CONTROL_MODES, *FOLD_CONTROL_MODES}  # distribution target (soft cross-entropy)
    SHUFFLED_MINORITY_MAPPING = "shuffled_minority_mapping.csv"
    
    def __init__(self, config: FineTuningConfig):
        self.config = config
        self.results_dataset_path = self._get_results_path()
        self.versioner = FineTuningRunVersioner(self.results_dataset_path / "finetuning")

        logger.success("✓ Setup completo")

    @cached_property
    def fine_tune_output_dir(self) -> Path:
        """Creates the versioned run folder (vN_<name>) on first access and saves the config used"""
        if self.config.resume_from:
            return self.versioner.resume_run_dir(self.config.resume_from)

        run_name =self.config.run_name or FineTuningRunVersioner.default_run_name(
            model_name=self.config.model_name,
            training_mode=self.config.training_mode,
            run_type=self.config.run_type,
            instance_selection_method=self.config.is_method if self.config.use_instance_selection else None,
        )
        if not self.config.run_name and self.config.is_sweep:
            run_name += f"_curva-{self.config.is_sweep.param}"
        run_dir = self.versioner.create_run_dir(run_name)
        self.versioner.save_config(run_dir, self.config.request.model_dump(mode="json"))
        return run_dir
    
    def _get_results_path(self) -> Path:
        """Gets the results path"""
        specific_date = self.config.specific_date
        
        if specific_date == "latest":
            specific_date = get_latest_results_date(
                self.config.results_dir,
                self.config.dataset_name
            )
        
        return self.config.results_dir / self.config.dataset_name / specific_date
    
    def remove_problematic_instances(self, df_annotations: pd.DataFrame) -> pd.DataFrame:
        """Removes problematic instances identified in the consensus"""
        problematic_cases_path = (
            self.results_dataset_path / "consensus" / "problematic_cases.csv"
        )
        
        if problematic_cases_path.exists():
            df_problematic = pd.read_csv(problematic_cases_path)
            df_annotations = df_annotations[
                    ~df_annotations["text_id"].isin(df_problematic["text_id"])
            ].reset_index(drop=True)
            
            logger.info(f"Removidas {len(df_problematic)} instâncias problemáticas")
        
        return df_annotations
    
    def remove_invalid_instances(self, df_annotations: pd.DataFrame) -> pd.DataFrame:
        """Removes instances with invalid labels (-1)"""
        df_invalid = df_annotations.loc[
            df_annotations["label"] == -1 
        ]

        df_annotations = df_annotations[
            ~df_annotations["text_id"].isin(df_invalid["text_id"])
        ].reset_index(drop=True)
        
        logger.info(f"Removidas {len(df_invalid)} instâncias inválidas")

        return df_annotations

    def apply_instance_selection(self, df_annotations: pd.DataFrame, params: Optional[dict] = None) -> tuple[pd.DataFrame, dict]:
        """Keeps only the selected instances (selection versioned by params) and returns the training summary"""
        before = len(df_annotations)

        if not self.config.use_instance_selection:
            logger.info("Seleção de instâncias desativada (use_instance_selection=False).")
            return df_annotations, self._training_summary(before, before)

        is_pipeline = InstanceSelectionPipeline(
            InstanceSelectionConfig(
                dataset_name=self.config.dataset_name,
                results_dir=str(self.config.results_dir),
                specific_date=self.results_dataset_path.name,
                method=self.config.is_method,
                params=params if params is not None else self.config.is_params,
                random_state=self.config.seed,
            )
        )
        selected_ids = set(is_pipeline.load_or_run()["text"].apply(get_text_id_from_text))
        df_selected = df_annotations[df_annotations["text_id"].isin(selected_ids)].reset_index(drop=True)

        logger.info(
            f"Seleção de instâncias [{is_pipeline.store.run_dir.name}]: "
            f"{before} → {len(df_selected)} (removidas {before - len(df_selected)})"
        )
        summary = self._training_summary(
            before,
            len(df_selected),
            selection_dir=is_pipeline.store.run_dir.name,
            params=is_pipeline.store.params,
            stats=is_pipeline.store.load_report(),
        )
        return df_selected, summary

    def _training_summary(self, before: int, after: int, **instance_selection) -> dict:
        """Size of the annotated set before/after selection (points of the retention × F1 curve)"""
        return {
            "annotated_instances": before,
            "kept_instances": after,
            "retention": after / before if before else None,
            "instance_selection": {
                "enabled": self.config.use_instance_selection,
                "method": self.config.is_method if self.config.use_instance_selection else None,
                **instance_selection,
            },
        }

    @cached_property
    def consensus_data(self) -> pd.DataFrame:
        """
        Consensus dataset (`consensus/dataset_consenso.csv`, generated by
        `src/run_consensus.py`) or, if it does not exist yet, computed on the fly via
        `ConsensusPipeline`.
        """
        consensus_path = ConsensusPipeline.dataset_path(self.results_dataset_path)

        if consensus_path.exists():
            logger.info(f"Consenso existente reutilizado: {consensus_path}")
            df = pd.read_csv(consensus_path)
        else:
            logger.warning(f"'{consensus_path.name}' não encontrado — calculando consenso...")
            consensus_config = ConsensusConfig(
                dataset_name=self.config.dataset_name,
                results_dir=str(self.config.results_dir),
                specific_date=self.results_dataset_path.name,
            )
            consensus_pipeline = ConsensusPipeline(consensus_config)
            result_consensus = consensus_pipeline.run()
            df = result_consensus["df_with_consensus"]
        return df

    def load_aggregated_data(self) -> pd.DataFrame:
        """Loads annotated data in AGGREGATED mode (consensus / majority vote)."""
        logger.info("Carregando dados anotados (modo AGREGADO)...")
        df = self.consensus_data.copy()
        logger.info(f"Anotado: {len(df)} exemplos")

        df["text"] = df["text"].str.strip()
        df["text_id"] = df["text"].apply(get_text_id_from_text)

        # Annotated dataset (consensus)
        df_annotations = (
            df[["text_id", "text", "resolved_annotation"]]
            .rename(columns={"resolved_annotation": "label"})
        )
        df_annotations = add_label_description(
            df_annotations,
            dataset_name=self.config.dataset_name
        )
        
        df_annotations = self.remove_invalid_instances(df_annotations)
        df_annotations = self.remove_problematic_instances(df_annotations)

        return df_annotations

    def load_perspectivism_data(self) -> pd.DataFrame:
        """
        Loads data in PERSPECTIVISM mode via `PerspectivismPipeline`.

        Symmetric to the aggregated mode (which uses `ConsensusPipeline`): the pipeline
        generates or reuses the perspectivism dataset
        (`perspectivismo/dataset_perspectivismo.csv`) from `annotations.csv`
        — one row per LLM (`<modelo>_consensus` columns), without depending on the
        aggregated consensus.

        It then applies the same `text_id` cleaning steps as the aggregated
        mode (`remove_problematic_instances`; instance selection is
        applied in `run`), which work via `isin` and handle repeated `text_id`.
        """
        logger.info("Carregando dados anotados (modo PERSPECTIVISMO)...")

        perspectivism_config = PerspectivismConfig(
            dataset_name=self.config.dataset_name,
            results_dir=str(self.config.results_dir),
            specific_date=self.results_dataset_path.name,
        )
        perspectivism_pipeline = PerspectivismPipeline(perspectivism_config)
        df_annotations = perspectivism_pipeline.run()

        df_annotations = self.remove_problematic_instances(df_annotations)

        return df_annotations

    def load_hf_splits_data(self) -> dict:
        """Loads each fold's training partition (only its IDs are used) and its test set"""
        logger.info("Carregando dados de avaliação (folds)...")
    
        splits = {}
        fold = 0

        while True:
            try:
                logger.info(f"Carregando fold {fold}...")
                train_config = DatasetConfig(
                    hf_file=f"train_fold_{fold}.parquet",
                )

                test_config = DatasetConfig(
                    hf_file=f"test_fold_{fold}.parquet",
                )

                df_train, _ = load_hf_dataset_as_dataframe(
                    dataset_name=self.config.dataset_name,
                    cache_dir=self.config.cache_dir,
                    dataset_global_config=train_config,
                )

                df_test, _ = load_hf_dataset_as_dataframe(
                    dataset_name=self.config.dataset_name,
                    cache_dir=self.config.cache_dir,
                    dataset_global_config=test_config,
                )

                splits[fold] = {
                    "train": df_train,
                    "test": df_test
                }

                logger.info(
                    f"Fold {fold}: train={len(df_train)}, test={len(df_test)} \n"
                )

                fold += 1

            except Exception as e:
                logger.info(f"Parando em fold {fold} (não encontrado).")
                break
        
        logger.info(f"Total de folds carregados: {len(splits)}")
        
        return splits
    
    def align_datasets_splits(
        self,
        splits: dict,
        annotated_df: pd.DataFrame,
        allow_duplicate_ids: bool = False,
        train_transform=None,
    ) -> Dict[int, Dict[str, Dataset]]:
        """Aligns the HF splits with the annotated data.

        `allow_duplicate_ids=True` (perspectivism mode) lets the same
        `text_id` appear more than once in the training set (one row per
        LLM), disabling the uniqueness check that applies to the aggregated mode.
        """
        aligner = CVSplitAligner(
            splits,
            id_column="text_id",
            allow_duplicate_ids=allow_duplicate_ids,
            train_transform=train_transform,
        )
        aligned_splits = aligner.align_datasets_splits(annotated_df)

        return aligned_splits
    
    def create_training_args(self, output_dir: Path) -> TrainingArguments:
        """Creates the training arguments"""
        return TrainingArguments(
            output_dir=output_dir,
            eval_strategy="no",
            save_strategy="epoch",
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.train_batch_size,
            per_device_eval_batch_size=self.config.eval_batch_size,
            weight_decay=self.config.weight_decay,
            load_best_model_at_end=False,
            logging_strategy="epoch",
            save_total_limit=1,
            seed=self.config.seed,
        )
    
    def run_fine_tuning(
        self,
        split: Dict[str, Dataset],
        label_schema: LabelSchema,
        experiment_name: str,
        output_dir: Path,
    ) -> dict:
        """Runs fine-tuning on a single fold"""
        logger.info(f"Iniciando fine-tuning: {experiment_name}")
        
        training_args = self.create_training_args(output_dir)
        
        fine_tuner = SupervisedFineTuner(
            model_name=self.config.model_name,
            training_args=training_args,
            label_schema=label_schema,
            tokenizer=HFTokenizer(
                model_name=self.config.model_name,
                max_length=self.config.max_length
            ),
            model_factory=ModelFactory,
            trainer_builder=self.trainer_builder,
            metrics_computer=MetricsComputer(),
        )

        result = fine_tuner.run_fold(split)
        
        logger.success(f"Fine-tuning concluído: {experiment_name}")
        logger.info(f"Accuracy: {result['eval_accuracy']:.4f}, F1 Macro: {result['eval_f1_macro']:.4f}")
        
        return result
    
    def run_cross_validation(
        self,
        cv_splits: pd.DataFrame,
        label_schema: LabelSchema,
        experiment_name: str,
        output_dir: Path,
        max_parallel_folds: int = 4,
    ):
        """Runs cross-validation"""
        logger.info(f"\n🚀 Cross-validation: {experiment_name}")
        
        training_args = self.create_training_args(output_dir)

        # factory
        factory = FineTunerFactory(
            model_name=self.config.model_name,
            training_args=training_args,
            label_schema=label_schema,
            tokenizer=HFTokenizer(
                model_name=self.config.model_name,
                max_length=self.config.max_length
            ),
            model_factory=ModelFactory,
            trainer_builder=self.trainer_builder,
            metrics_computer=MetricsComputer(),
        )

        # cross-validator
        cv = CrossValidator(fine_tuner_factory=factory, max_parallel_folds=max_parallel_folds)

        results = cv.run(
            cv_splits=cv_splits,
            fine_tune_type="supervised",
        )

        logger.success(f"CV finalizado: {experiment_name}")
        logger.info(results)

        return results
    
    def load_replicated_data(self) -> pd.DataFrame:
        """Replicated majority: each text's majority label repeated REPLICATION_FACTOR times (replication control)"""
        df_annotations = self.load_aggregated_data()
        logger.info(f"Majoritário replicado: {len(df_annotations)} textos × {self.REPLICATION_FACTOR}")
        return pd.concat([df_annotations] * self.REPLICATION_FACTOR, ignore_index=True)

    def load_soft_label_data(self) -> pd.DataFrame:
        """Soft labels: one row per text with the distribution of the LLMs' valid votes"""
        df_annotations = SoftLabelDatasetBuilder(self.config.dataset_name).build(self.consensus_data)
        return self.remove_problematic_instances(df_annotations)

    @cached_property
    def vote_columns(self) -> list[str]:
        """Columns with each LLM's vote (`<modelo>_consensus`) in the consensus dataset"""
        return PerspectivismDatasetBuilder(self.config.dataset_name).detect_llm_label_columns(self.consensus_data)

    def remove_invalid_vote_instances(self, df_annotations: pd.DataFrame) -> pd.DataFrame:
        """Removes the texts where some LLM voted invalid (-1), in all regimes (same set of texts)"""
        consensus = self.consensus_data
        invalid = consensus.loc[(consensus[self.vote_columns] == -1).any(axis=1), "text"]
        invalid_ids = set(invalid.astype(str).str.strip().apply(get_text_id_from_text))

        before = df_annotations["text_id"].nunique()
        df_annotations = df_annotations[~df_annotations["text_id"].isin(invalid_ids)].reset_index(drop=True)
        logger.info(f"Removidos {before - df_annotations['text_id'].nunique()} textos com voto inválido (-1) de alguma LLM")
        return df_annotations

    def load_annotations(self) -> pd.DataFrame:
        """Loads the annotated training set according to training_mode (RQ6 regimes)"""
        loaders = {
            "aggregated": self.load_aggregated_data,
            "aggregated_replicated": self.load_replicated_data,
            "perspectivism": self.load_perspectivism_data,
            "soft_labels": self.load_soft_label_data,
            "label_smoothing": self.load_soft_label_data,
            "shuffled_minority": self.load_soft_label_data,
            "permuted_minority": self.load_soft_label_data,
            "restricted_permuted_minority": self.load_soft_label_data,
        }
        df_annotations = self.remove_invalid_vote_instances(loaders[self.config.training_mode]())
        # Controls: the target is derived from the vote distribution already without invalid texts (3x0 and 2x1 only)
        if self.config.training_mode in self.CONTROL_MODES:
            df_annotations = self.control_target_builder().transform(df_annotations)
        return df_annotations

    def control_target_builder(self):
        """Control target builder; the shuffled minority saves the text → drawn class mapping in the run folder"""
        if self.config.training_mode == "label_smoothing":
            return LabelSmoothingTargetBuilder()
        return ShuffledMinorityTargetBuilder(
            classes=SoftLabelDatasetBuilder(self.config.dataset_name).classes,
            seed=self.config.seed,
            mapping_path=self.fine_tune_output_dir / self.SHUFFLED_MINORITY_MAPPING,
        )

    def fold_train_transform(self):
        """Permuted minorities: (fold, train) → train with the minority permuted within that fold's (majority, dissenter) blocks"""
        if self.config.training_mode not in self.FOLD_CONTROL_MODES:
            return None
        consensus = self.consensus_data.assign(text_id=self.consensus_data["text"].astype(str).str.strip().apply(get_text_id_from_text))
        consensus = consensus.drop_duplicates("text_id").set_index("text_id")
        params = dict(
            classes=SoftLabelDatasetBuilder(self.config.dataset_name).classes,
            seed=self.config.seed,
            votes=consensus[self.vote_columns].rename(columns=lambda c: c.removesuffix("_consensus")),
            mapping_dir=self.fine_tune_output_dir / f"{self.config.training_mode}_mapping",  # fold_k.csv per fold
        )
        if self.config.training_mode == "restricted_permuted_minority":  # the only regime that reads the training texts' benchmark labels
            builder = RestrictedPermutedMinorityTargetBuilder(**params, reference=consensus["ground_truth"])
        else:
            builder = PermutedMinorityTargetBuilder(**params)
        return lambda fold, df: builder.for_fold(fold, df, column="label")

    @property
    def trainer_builder(self) -> type[TrainerBuilder]:
        return SoftLabelTrainerBuilder if self.config.training_mode in self.SOFT_TARGET_MODES else TrainerBuilder

    def _results_path(self, output_dir: Path) -> Path:
        """Training results file (per-mode suffix so as not to overwrite the aggregated one)"""
        results_suffix = "" if self.config.training_mode == "aggregated" else f"_{self.config.training_mode}"
        return output_dir / f"{self.config.model_name}{results_suffix}_fine_tuning_results.json"

    @staticmethod
    def _save_json(path: Path, data: dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    def run(self, run_type: str = "single", max_parallel_folds: int = 4) -> dict:
        """Runs the full pipeline (one training, or one per value of the instance selection sweep)"""
        logger.info("=" * 60)
        logger.info("Iniciando pipeline de fine-tuning")
        logger.info("=" * 60)

        logger.add(self.fine_tune_output_dir / "pipeline.log", enqueue=True)

        # Data and folds loaded once; instance selection is applied per training
        df_annotations = self.load_annotations()
        label_schema = LabelSchema.from_dataframe(df_annotations)
        logger.info(f"Labels: {label_schema.id2label}")
        cv_splits_hf = self.load_hf_splits_data()

        if self.config.is_sweep:
            results = self.run_instance_selection_curve(df_annotations, label_schema, cv_splits_hf, run_type, max_parallel_folds)
        else:
            df_train, summary = self.apply_instance_selection(df_annotations)
            self._save_json(self.fine_tune_output_dir / "training_data_summary.json", summary)
            results = self._train(df_train, label_schema, cv_splits_hf, self.fine_tune_output_dir, run_type, max_parallel_folds)

        if self.config.export_dir:
            RunExporter(self.config.results_dir, self.config.export_dir, os.getenv("RESULTS_REMOTE")).export(self.fine_tune_output_dir)
        return results

    def run_instance_selection_curve(
        self,
        df_annotations: pd.DataFrame,
        label_schema: LabelSchema,
        cv_splits_hf: dict,
        run_type: str,
        max_parallel_folds: int,
    ) -> dict:
        """Trains one model per value of the IS parameter (others fixed) and saves the retention × macro-F1 curve to curve.csv"""
        sweep = self.config.is_sweep
        curve = []

        for value in sweep.values:
            params = {**self.config.is_params, sweep.param: value}
            point_dir = self.fine_tune_output_dir / f"{sweep.param}{value:g}"
            point_dir.mkdir(exist_ok=True)
            logger.info(f"Curva de IS: {sweep.param}={value:g}")

            df_train, summary = self.apply_instance_selection(df_annotations, params)
            self._save_json(point_dir / "training_data_summary.json", summary)
            results = self._train(df_train, label_schema, cv_splits_hf, point_dir, run_type, max_parallel_folds)

            curve.append(self._curve_point(sweep.param, value, summary, results))
            # Saves at each point: an interrupted job keeps the points already trained
            pd.DataFrame(curve).to_csv(self.fine_tune_output_dir / "curve.csv", index=False, encoding="utf-8")

        logger.success(f"Curva salva em: {self.fine_tune_output_dir / 'curve.csv'}")
        return {"curve": curve}

    @staticmethod
    def _curve_point(param: str, value: float, summary: dict, results: dict) -> dict:
        metrics = results.get("cv", results)  # cross-validation: {"mean", "std"}; single: direct value

        def mean_std(key):
            metric = metrics.get(key)
            return (metric["mean"], metric["std"]) if isinstance(metric, dict) else (metric, None)

        f1_mean, f1_std = mean_std("eval_f1_macro")
        return {
            param: value,
            "annotated_instances": summary["annotated_instances"],
            "kept_instances": summary["kept_instances"],
            "retention": summary["retention"],
            "f1_macro_mean": f1_mean,
            "f1_macro_std": f1_std,
            "accuracy_mean": mean_std("eval_accuracy")[0],
        }

    def _train(
        self,
        df_annotations: pd.DataFrame,
        label_schema: LabelSchema,
        cv_splits_hf: dict,
        output_dir: Path,
        run_type: str,
        max_parallel_folds: int,
    ) -> dict:
        """Aligns the folds with the training set, trains and saves the results to output_dir"""
        training_mode = self.config.training_mode
        label_tag = training_mode

        # Resume: an already completed training (e.g. earlier curve point) is read from disk instead of redone
        output_path = self._results_path(output_dir)
        if output_path.exists():
            logger.info(f"Resultados já existentes, treino pulado: {output_path}")
            with open(output_path, encoding="utf-8") as f:
                return json.load(f)

        DiskSpaceGuard().check(output_dir)

        # Soft labels and controls: the training label becomes the distribution (evaluation keeps the benchmark label)
        if training_mode in self.SOFT_TARGET_MODES:
            df_annotations = df_annotations.assign(label=df_annotations["soft_label"]).drop(columns="soft_label")

        cv_aligned_annotaded_splits = self.align_datasets_splits(
            cv_splits_hf,
            df_annotations,
            allow_duplicate_ids=training_mode in self.DUPLICATE_ID_MODES,
            train_transform=self.fold_train_transform(),
        )

        # Run fine-tuning
        logger.info("\n" + "=" * 60)
        logger.info(f"Fine-tuning — regime '{training_mode}'")
        logger.info("=" * 60)

        if run_type == "single":
            logger.warning("⚠️ Modo 'single' é apenas para teste rápido. Use 'cross-validation' para avaliação robusta.")
            results = self.run_fine_tuning(
                split=cv_aligned_annotaded_splits[0],
                label_schema=label_schema,
                experiment_name=f"{label_tag}_single",
                output_dir=output_dir,
            )

        elif run_type == "cross-validation":
            results = self.run_cross_validation(
                cv_splits=cv_aligned_annotaded_splits,
                label_schema=label_schema,
                experiment_name=f"{label_tag}_cv",
                output_dir=output_dir,
                max_parallel_folds=max_parallel_folds
            )

        else:
            raise ValueError(f"Tipo de execução desconhecido: {run_type}")

        # Calibration and performance per LLM agreement pattern (3x0 × 2x1)
        results["calibration_by_agreement"] = CalibrationByAgreement.from_consensus(self.consensus_data, self.vote_columns).evaluate(output_dir)
        self._save_json(output_dir / "calibration_by_agreement.json", results["calibration_by_agreement"])

        self._save_json(output_path, results)
        logger.success(f"\nResultados salvos em: {output_path}")

        # Deletes the checkpoints' weights; each fold's final weights stay in final_model/
        clean_checkpoints(output_dir)

        return results

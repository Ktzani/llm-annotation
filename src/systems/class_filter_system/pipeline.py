"""
Two-phase annotation pipeline (class filter + zero-shot LLM).

Per outer fold (auto-discovered on the HF Hub, as in fine-tuning):
  1. Loads the fold's training set.
  2. Splits the training set into chunks; sets aside the held-out (the LLM annotates;
     the classifier trains on the rest). No leakage: the classifier never sees it.
  3. Phase 1: trains the filter on the fit part; predicts probabilities on the held-out.
  4. Measures recall@k (Phase 2 accuracy ceiling) and derives the top-k candidates.
  5. Phase 2: the LLM annotates the held-out zero-shot, seeing only the k candidates.
  6. Evaluates against the ground truth and persists the artifacts per fold.

With `filter_active=False`, annotates the SAME held-out with ALL classes — a
comparable baseline over exactly the same texts.
"""
import sys
import json
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from src.api.schemas.annotation_experiment.dataset import DatasetConfig
from src.api.services.prompt_factory import get_prompt_template
from src.utils.data_loader import load_hf_dataset_as_dataframe
from src.utils.get_text_id_from_text import get_text_id_from_text
from src.systems.llm_annotation_system.pipeline import AnnotationConfig
from src.systems.llm_annotation_system.annotation.llm_annotator import LLMAnnotator
from src.systems.llm_annotation_system.core.evaluate_model_metrics import evaluate_model_metrics

from src.systems.class_filter_system.classifiers.factory import get_class_filter
from src.systems.class_filter_system.folds.inner_split import inner_split
from src.systems.class_filter_system.validation.recall_at_k import recall_at_k_sweep
from src.systems.class_filter_system.versioning.run_versioner import TwoPhaseRunVersioner


class TwoPhaseAnnotationPipeline:
    """Orchestrates the two-phase annotation per fold, respecting the existing split."""

    def __init__(self, config: AnnotationConfig):
        """
        Args:
            config: AnnotationConfig object (the same one built by run_annotation),
                with `class_filter` already populated from the experiment.
        """
        self.config = config
        self.cf = config.class_filter
        self.prompt_template = get_prompt_template(config.prompt_type, config.custom_prompt)
        logger.success("✓ Setup 2 fases completo")

    # ------------------------------------------------------------------
    # Fold discovery (same convention as fine-tuning)
    # ------------------------------------------------------------------
    def _load_train_fold(self, fold: int) -> Optional[pd.DataFrame]:
        """Loads train_fold_{fold}.parquet as a DataFrame (text, label). None if missing.

        Respects `sample_size`/`random_state` from the experiment's `dataset_config` —
        useful to limit the fold size in smoke tests (the held-out is a fraction
        of that total).
        """
        hf_file = self.cf.train_fold_pattern.format(fold=fold)
        fold_config = DatasetConfig(
            hf_file=hf_file,
            sample_size=self.config.dataset_config.sample_size,
            random_state=self.config.dataset_config.random_state,
        )
        try:
            df, _categories = load_hf_dataset_as_dataframe(
                dataset_name=self.config.dataset_name,
                cache_dir=self.config.cache_dir,
                dataset_global_config=fold_config,
            )
            return df
        except Exception as e:
            logger.info(f"Fold {fold} indisponível ({hf_file}): parando descoberta. [{e}]")
            return None

    # ------------------------------------------------------------------
    # Annotation of a held-out (Phase 2), with or without filter
    # ------------------------------------------------------------------
    async def _annotate_holdout(
        self,
        df_holdout: pd.DataFrame,
        categories: list,
        candidates_by_text_id: Optional[dict],
        out_dir: Path,
        checkpoint_dir: Path,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # The checkpoint (intermediate.csv) lives in <run>/_checkpoints/, per fold/variant —
        # resuming the run (resume_from) skips the text_ids already annotated. The final
        # artifacts (annotations.csv, model_metrics.csv) go to `out_dir`.
        annotator = LLMAnnotator(
            dataset_name=self.config.dataset_name,
            models=self.config.models,
            categories=categories,
            cache_dir=self.config.cache_dir,
            results_dir=str(checkpoint_dir),
            prompt_template=self.prompt_template,
            use_cache=self.config.use_cache,
            use_alternative_params=self.config.use_alternative_params,
            keep_alive=self.config.keep_alive,
            candidates_by_text_id=candidates_by_text_id,
        )

        texts = df_holdout["text"].tolist()
        df_ann = await annotator.annotate_dataset(
            texts=texts,
            num_repetitions=self.config.num_repetitions,
            intermediate=self.config.intermediate,
            model_strategy=self.config.model_strategy,
            rep_strategy=self.config.rep_strategy,
            max_concurrent_texts=self.config.max_concurrent_texts,
        )
        df_ann = df_ann.drop_duplicates(subset=["text_id"])

        # Keeps only the current held-out: if the stable checkpoint accumulated text_ids
        # from a previous held-out (e.g. different random_state), they are discarded.
        holdout_ids = set(df_holdout["text_id"])
        df_ann = df_ann[df_ann["text_id"].isin(holdout_ids)]

        df_gt = df_holdout[["text_id", "label"]].rename(columns={"label": "ground_truth"})
        df_ann = df_ann.merge(df_gt, on="text_id", how="left")

        df_ann.to_csv(out_dir / "annotations.csv", index=False)
        evaluate_model_metrics(
            df_ann,
            models=annotator.models,
            ground_truth_col="ground_truth",
            output_dir=out_dir,
        )
        logger.success(f"✓ Anotações + métricas em: {out_dir}")

    # ------------------------------------------------------------------
    # Phase 1 (filter) + per-fold orchestration
    # ------------------------------------------------------------------
    async def run(self, run_baseline: bool = False) -> Path:
        """
        Runs the two-phase annotation for all outer folds.

        Args:
            run_baseline: if True, also annotates the SAME held-out of each fold with
                all classes (comparable baseline, same texts).
        """
        versioner = TwoPhaseRunVersioner(Path(self.config.results_dir) / self.config.dataset_name)
        base_dir = versioner.get_run_dir(self.cf.resume_from)
        versioner.save_config(base_dir, self.config.request.model_dump(mode="json"))
        self.run_dir = base_dir

        # Checkpoint inside the run: a new run starts from scratch, resume_from resumes
        checkpoint_root = versioner.checkpoint_dir(base_dir)

        recall_frames = []
        fold = 0
        while True:
            df_train = self._load_train_fold(fold)
            if df_train is None:
                break

            logger.info("=" * 60)
            logger.info(f"FOLD {fold} | treino: {len(df_train)} textos")

            df_train = df_train.copy()
            df_train["text"] = df_train["text"].astype(str)
            df_train["text_id"] = df_train["text"].apply(get_text_id_from_text)

            # Some datasets (e.g. dblp) have DUPLICATE texts. Dedup by text_id
            # BEFORE the inner split solves two problems:
            #   (1) a held-out with repeated text_id would collapse `candidates_by_text_id`
            #       (dict keyed by text_id), breaking the coverage assert; and
            #   (2) leakage — the same instance landing in fit AND held-out would make the
            #       LR train on the text it later predicts.
            before = len(df_train)
            df_train = df_train.drop_duplicates(subset="text_id").reset_index(drop=True)
            if before != len(df_train):
                logger.warning(
                    f"FOLD {fold}: removidas {before - len(df_train)} duplicatas de "
                    f"text_id antes do split (evita colapso de candidatas e vazamento)"
                )

            categories = sorted(df_train["label"].unique().tolist())

            # Inner split: fit part x held-out
            df_fit, df_holdout = inner_split(
                df_train,
                n_inner_folds=self.cf.n_inner_folds,
                holdout_fold_index=self.cf.holdout_fold_index,
                random_state=self.cf.random_state,
                label_column="label",
            )
            df_holdout = df_holdout.reset_index(drop=True)

            # Phase 1: trains the filter on the fit part, predicts on the held-out
            filt = get_class_filter(
                self.cf.method,
                random_state=self.cf.random_state,
                **self.cf.params,
            )
            filt.fit(df_fit["text"].tolist(), df_fit["label"].tolist())
            proba = filt.predict_proba(df_holdout["text"].tolist())

            # recall@k (ceiling) — on the SAME held-out and with the SAME proba as the candidates
            df_recall = recall_at_k_sweep(
                y_true=df_holdout["label"].tolist(),
                proba=proba,
                classes=filt.classes_,
                k_values=self.cf.k_sweep,
            )
            df_recall.insert(0, "fold", fold)
            recall_frames.append(df_recall)
            fold_dir = base_dir / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            df_recall.to_csv(fold_dir / "recall_at_k.csv", index=False)
            logger.info(f"recall@k (fold {fold}):\n{df_recall.to_string(index=False)}")

            # Top-k candidates (canonical order) -> map text_id -> [classes]
            topk = filt.topk(df_holdout["text"].tolist(), k=self.cf.k)
            candidates_by_text_id = {
                tid: cands
                for tid, cands in zip(df_holdout["text_id"].tolist(), topk)
            }
            assert len(candidates_by_text_id) == len(df_holdout), "cobertura de candidatas incompleta"

            with open(fold_dir / "filter_report.json", "w", encoding="utf-8") as f:
                json.dump({
                    "fold": fold,
                    "method": self.cf.method,
                    "k": self.cf.k,
                    "n_classes": len(filt.classes_),
                    "classes": filt.classes_,
                    "n_fit": len(df_fit),
                    "n_holdout": len(df_holdout),
                    "recall_at_k": df_recall.drop(columns=["fold"]).to_dict("records"),
                }, f, indent=2, ensure_ascii=False)

            # Phase 2: LLM annotates the held-out with a reduced label space
            await self._annotate_holdout(
                df_holdout,
                categories,
                candidates_by_text_id,
                out_dir=fold_dir / "filtered",
                checkpoint_dir=checkpoint_root / f"fold_{fold}" / "filtered",
            )

            # Comparable baseline (same texts, all classes)
            if run_baseline:
                await self._annotate_holdout(
                    df_holdout,
                    categories,
                    None,
                    out_dir=fold_dir / "baseline",
                    checkpoint_dir=checkpoint_root / f"fold_{fold}" / "baseline",
                )

            fold += 1

        if fold == 0:
            logger.error(
                f"Nenhum fold encontrado para '{self.config.dataset_name}' "
                f"(padrão: {self.cf.train_fold_pattern})."
            )
            return base_dir

        # Aggregation of recall@k across folds (micro = accuracy ceiling; macro = f1-macro ceiling)
        df_all = pd.concat(recall_frames, ignore_index=True)
        df_all.to_csv(base_dir / "recall_at_k_all_folds.csv", index=False)
        metric_cols = [c for c in ("recall_at_k", "recall_at_k_macro") if c in df_all.columns]
        df_agg = (
            df_all.groupby("k")[metric_cols]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        # flattens the column MultiIndex: recall_at_k_mean, recall_at_k_macro_mean, ...
        df_agg.columns = ["k" if c[0] == "k" else f"{c[0]}_{c[1]}" for c in df_agg.columns]
        df_agg.to_csv(base_dir / "recall_at_k_aggregated.csv", index=False)
        logger.success(f"✓ Pipeline 2 fases finalizado em {fold} folds. Artefatos: {base_dir}")
        logger.info(f"recall@k agregado:\n{df_agg.to_string(index=False)}")

        return base_dir

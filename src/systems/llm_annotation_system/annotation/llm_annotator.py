"""
LLM Annotator - Main class
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from collections import Counter
from loguru import logger
import asyncio
import os
import threading
import time

from src.systems.llm_annotation_system.core.llm_provider import LLMProvider
from src.systems.llm_annotation_system.core.cache_manager import CacheManager, LangChainCacheManager
from src.systems.llm_annotation_system.core.response_processor import ResponseProcessor
from src.systems.llm_annotation_system.core.model_variants import AlternativeParamsSelection, ModelVariantResolver
from src.systems.llm_annotation_system.annotation.annotation_engine import AnnotationEngine
from src.systems.llm_annotation_system.annotation.execution_estrategy import ExecutionStrategy

from src.config.prompts import BASE_ANNOTATION_PROMPT
from src.utils.get_text_id_from_text import get_text_id_from_text

_CHECKPOINT_WRITE_LOCK = threading.Lock()

# Run environment written in each checkpoint row (e.g. ANNOTATION_RUN_ENV=runpod)
RUN_ENV_COLUMN = "run_env"
LEGACY_RUN_ENV = "vm"
RUN_ENV = os.getenv("ANNOTATION_RUN_ENV", LEGACY_RUN_ENV)

class LLMAnnotator:
    """
    Main class for automatic annotations
    
    Coordinates components:
    - LLMProvider: manages LLMs
    - CacheManager: manages the cache
    - ResponseProcessor: processes responses
    - ModelVariantResolver: resolves parameter variations (alternative_params)
    - AnnotationEngine: performs the annotations
    """
    
    def __init__(
        self,
        dataset_name: str,
        models: List[str],
        categories: List[str],
        cache_dir: str,
        results_dir: str,
        prompt_template = BASE_ANNOTATION_PROMPT,
        examples: Optional[List[Dict]] = None,
        use_cache: bool = True,
        use_alternative_params: AlternativeParamsSelection = False,
        keep_alive: int | str | None = None,
        candidates_by_text_id: Optional[Dict[str, List[int]]] = None,
    ):
        """
        Args:
            models: List of models
            categories: List of categories
            api_keys: API keys
            cache_dir: Cache directory
            results_dir: Results directory
            use_langchain_cache: If True, uses the LangChain cache
            use_alternative_params: alternative_params selection (see ModelVariantResolver)
            candidates_by_text_id: Optional map text_id -> candidate classes from
                Phase 1. When None (default), the LLM sees all classes (baseline).
        """
        self.models = models
        self.categories = categories
        self.cache_dir = Path(cache_dir)
        
        self.results_dir = Path(results_dir)
        self.results_dir = self.results_dir.joinpath(dataset_name)
        
        self.use_alternative_params = use_alternative_params
        self.use_cache = use_cache
        
        # Create directories
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.results_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize components
        self.llm_provider = LLMProvider(keep_alive=keep_alive)
        self.cache_manager = CacheManager(cache_dir, enabled=use_cache)
        self.langchain_cache = LangChainCacheManager(cache_dir, enabled=use_cache)
        self.response_processor = ResponseProcessor(categories)
        self.variant_resolver = ModelVariantResolver(use_alternative_params)
        self.annotation_engine = AnnotationEngine(
            llm_provider=self.llm_provider,
            cache_manager=self.cache_manager,
            response_processor=self.response_processor,
            dataset_name=dataset_name,
            prompt_template=prompt_template,
            examples=examples,
            candidates_by_text_id=candidates_by_text_id,
        )
        
        # Apply the alternative_params selection (e.g. "alt2" or {"llama3.1-8b": "alt2"})
        if use_alternative_params:
            self.models = self.variant_resolver.expand(models)
            logger.info(f"Alternative params ({use_alternative_params}): executando {self.models}")

        # Initialize LLMs
        self.llms = self._initialize_llms()

        logger.info(f"LLMAnnotator inicializado")
        logger.info(f"Modelos: {len(self.models)} | Categorias: {len(categories)}")

    def _initialize_llms(self) -> Dict[str, Any]:
        """Initializes all LLMs"""
        llms = {}
        for model in self.models:
            llms[model] = self.llm_provider.initialize_llm(model)
        return llms
        
    def get_cache_stats(self) -> Dict:
        """Returns cache statistics"""
        return self.cache_manager.stats()
    
    def get_langchain_cache_stats(self) -> Dict:
        """Returns LangChain cache statistics"""
        return self.langchain_cache.stats()
    
    def get_models(self) -> List[str]:
        """Returns the list of models used"""
        return self.models
    
    async def annotate_single(
        self,
        text: str,
        model: str,
        num_repetitions: int = 1,
        rep_strategy: ExecutionStrategy = ExecutionStrategy.SEQUENTIAL
    ) -> List[str]:
        """
        Annotates a single text
        
        Args:
            text: Text to annotate
            model: Model to use
            num_repetitions: Number of repetitions
            prompt_template: Prompt template
            examples: Few-shot examples
            use_cache: If True, uses the cache
            rep_strategy: Run the repetitions within each model sequentially or in parallel
            
        Returns:
            List of classifications
        """
        return await self.annotation_engine.annotate(
            text=text,
            model=model,
            llm=self.llms[model],
            num_repetitions=num_repetitions,
            use_cache=self.use_cache,
            rep_strategy=rep_strategy
        )

    async def _annotate_model(
        self,
        text: str,
        model: str,
        num_repetitions: int,
        rep_strategy: ExecutionStrategy
    ) -> dict:
        start = time.perf_counter()

        annotations = await self.annotate_single(
            text=text,
            model=model,
            num_repetitions=num_repetitions,
            rep_strategy=rep_strategy
        )
        
        labels = [a["label"] for a in annotations]
        
        end = time.perf_counter()

        elapsed = end - start

        result = {}

        for rep_idx, annotation in enumerate(annotations):
            result[f"{model}_rep{rep_idx+1}"] = annotation["label"]
            result[f"{model}_rep{rep_idx+1}_conf"] = annotation["confidence"]

        most_common = Counter(labels).most_common(1)[0]
        
        result[f"{model}_consensus"] = int(most_common[0])
        result[f"{model}_consensus_score"] = float(
            most_common[1] / len(labels)
        )
        
        result[f"{model}_annotation_time_sec"] = elapsed

        return result
    
    async def annotate_dataset(
        self,
        texts: List[str],
        num_repetitions: Optional[int] = 1,
        intermediate: int = 10,
        model_strategy: ExecutionStrategy = ExecutionStrategy.SEQUENTIAL,
        rep_strategy: ExecutionStrategy = ExecutionStrategy.SEQUENTIAL,
        max_concurrent_texts: int = 5
    ) -> pd.DataFrame:
        """
        Annotates a full dataset of texts.

        Coordinates the annotation of multiple texts in parallel within the
        concurrency limit, saves results in batches to the intermediate
        checkpoint and returns the final DataFrame with all annotations.

        Args:
            texts: List of texts to annotate
            num_repetitions: Number of repetitions per model
            intermediate: Saves every N processed texts
            model_strategy: Sequential or parallel across models
            rep_strategy: Sequential or parallel across repetitions
            max_concurrent_texts: Limit of texts processed simultaneously

        Returns:
            DataFrame with all annotations (including the ones already
            in the checkpoint)
        """
        self._log_run_info(
            texts, num_repetitions, model_strategy, rep_strategy,
            intermediate, max_concurrent_texts
        )

        file_path = self.results_dir / "intermediate.csv"
        processed_ids = self._load_checkpoint(file_path)

        semaphore = asyncio.Semaphore(max_concurrent_texts)
        metrics_lock = asyncio.Lock()
        buffer_lock = asyncio.Lock()
        buffer: list[dict] = []

        # Discards one call per model BEFORE starting the timer.
        await self._warmup(model_strategy)

        completed = 0
        total_time = 0.0
        start_global = time.perf_counter()

        async def process_text(text):
            """Annotates a text and adds it to the buffer; flushes if the batch is full."""
            nonlocal completed, total_time

            async with semaphore:
                start = time.perf_counter()
                text_results = await self._annotate_text(
                    text, num_repetitions, model_strategy, rep_strategy
                )
                elapsed = time.perf_counter() - start

                # Updates aggregate metrics (avg_time and throughput in tqdm)
                async with metrics_lock:
                    completed += 1
                    total_time += elapsed

                # Buffer + batch flush to avoid I/O per text
                async with buffer_lock:
                    buffer.append(text_results)
                    if len(buffer) >= intermediate:
                        await self._flush_buffer(buffer, file_path)

        # Filters texts already in the checkpoint (idempotent resume)
        # Explicit tasks: as_completed does not cancel pending tasks when the annotation is cancelled
        tasks = [
            asyncio.create_task(process_text(text))
            for text in texts
            if get_text_id_from_text(text) not in processed_ids
        ]
        remaining = len(tasks)

        pbar = tqdm(total=remaining, desc="Anotando", smoothing=0.05)
        try:
            for coro in asyncio.as_completed(tasks):
                await coro

                avg_time = total_time / completed
                total_elapsed = time.perf_counter() - start_global
                throughput = completed / total_elapsed

                pbar.update(1)
                pbar.set_postfix({
                    "avg_s": f"{avg_time:.2f}",
                    "it/s": f"{throughput:.2f}"
                })
        except asyncio.CancelledError:
            # Stops the ongoing calls and saves the already annotated texts for the resume
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._save_progress(buffer, file_path)
            logger.warning(f"Anotação cancelada: {completed}/{remaining} textos anotados salvos em {file_path}")
            raise
        finally:
            pbar.close()

        total_elapsed = time.perf_counter() - start_global
        logger.info("Finalizado ✅")
        logger.info(f"Tempo total: {total_elapsed:.2f}s")
        logger.info(f"Throughput médio: {remaining / total_elapsed:.2f} textos/s")

        # Flush whatever is left (last batch smaller than `intermediate`)
        await self._save_progress(buffer, file_path)

        return pd.read_csv(file_path)

    def _log_run_info(
        self,
        texts: List[str],
        num_repetitions: int,
        model_strategy: ExecutionStrategy,
        rep_strategy: ExecutionStrategy,
        intermediate: int,
        max_concurrent_texts: int
    ) -> None:
        """Logs the run parameters before starting the annotation."""
        total_annotations = len(texts) * len(self.models) * num_repetitions
        logger.info(f"Textos: {len(texts)} | Modelos: {len(self.models)} | Repetições: {num_repetitions}")
        logger.info(f"Total de anotações: {total_annotations}")
        logger.info(f"Strategy - Modelos: {model_strategy.name} | Repetições: {rep_strategy.name}")
        logger.info(f"Salvamento intermediário a cada {intermediate} textos")
        logger.info(f"Máximo de textos processados simultaneamente: {max_concurrent_texts}")

    def _load_checkpoint(self, file_path: Path) -> set:
        """
        Loads the intermediate checkpoint if it exists.

        Returns:
            text_ids already processed (empty if there is no checkpoint). Whether
            a header is needed is decided at write time, in `_append_chunk`.
        """
        if not file_path.exists():
            return set()

        # round_trip: the migration rewrites the file without losing float digits
        df_existing = pd.read_csv(file_path, float_precision="round_trip")
        if RUN_ENV_COLUMN not in df_existing.columns:
            self._add_run_env_column(df_existing, file_path)

        processed_ids = set(df_existing["text_id"].tolist())
        logger.info(f"Checkpoint encontrado: {len(processed_ids)} textos já processados | Ambiente atual: {RUN_ENV}")
        return processed_ids

    @staticmethod
    def _add_run_env_column(df_existing: pd.DataFrame, file_path: Path) -> None:
        """Migrates an old checkpoint: marks existing rows as LEGACY_RUN_ENV, in the same position as the new ones."""
        position = df_existing.columns.get_loc("text_len") + 1 if "text_len" in df_existing.columns else len(df_existing.columns)
        df_existing.insert(position, RUN_ENV_COLUMN, LEGACY_RUN_ENV)
        with _CHECKPOINT_WRITE_LOCK:
            df_existing.to_csv(file_path, index=False)
        logger.warning(f"Checkpoint sem '{RUN_ENV_COLUMN}': {len(df_existing)} linhas marcadas como '{LEGACY_RUN_ENV}'")

    async def _warmup(self, model_strategy: ExecutionStrategy) -> None:
        """
        Runs a discarded annotation to load the models into VRAM.

        The first request to a model not yet resident includes the time to
        load the weights, which would contaminate the first text's `annotation_time_sec`
        and, consequently, the `avg_s` and throughput of the whole run.
        The result is discarded and the time spent stays out of the timer.

        A failure here does not stop the run: if the warm-up does not work, the
        annotation goes on and only the first text gets an inflated time.
        """
        logger.info(f"Warm-up: carregando {len(self.models)} modelo(s) na VRAM...")
        start = time.perf_counter()

        try:
            await self._annotate_text(
                text="warmup",
                num_repetitions=1,
                model_strategy=model_strategy,
                rep_strategy=ExecutionStrategy.SEQUENTIAL,
            )
        except Exception as e:
            logger.warning(f"Warm-up falhou ({e}); seguindo com a anotação")
            return

        logger.info(f"Warm-up concluído em {time.perf_counter() - start:.2f}s")

    async def _annotate_text(
        self,
        text: str,
        num_repetitions: int,
        model_strategy: ExecutionStrategy,
        rep_strategy: ExecutionStrategy
    ) -> dict:
        """
        Annotates a single text with all configured models.

        Applies the `model_strategy` to decide between running the models in
        sequence or in parallel (via `asyncio.gather`).

        Returns:
            Dict with the text metadata (text_id, text, text_len) and the
            results of each model (labels, confidence, consensus, time).
        """
        text_results = {
            "text_id": get_text_id_from_text(text),
            "text": text,
            "text_len": len(text),
            RUN_ENV_COLUMN: RUN_ENV,
        }
        
        # ===============================
        # 🔁 SEQUENTIAL MODELS
        # ===============================
        if model_strategy == ExecutionStrategy.SEQUENTIAL:
            for model in self.models:
                result = await self._annotate_model(
                    text=text,
                    model=model,
                    num_repetitions=num_repetitions,
                    rep_strategy=rep_strategy
                )
                text_results.update(result)
                
        # ===============================
        # 🚀 PARALLEL MODELS
        # ===============================
        else:
            model_tasks = [
                self._annotate_model(
                    text=text,
                    model=model,
                    num_repetitions=num_repetitions,
                    rep_strategy=rep_strategy
                )
                for model in self.models
            ]
            for result in await asyncio.gather(*model_tasks):
                text_results.update(result)

        return text_results

    @staticmethod
    def _append_chunk(df_chunk: pd.DataFrame, file_path: Path) -> None:
        """
        Appends the chunk to the CSV, writing the header only if the file is empty.

        The header decision is made HERE, with the file already open in append
        (`tell() == 0` ⇒ new/empty file), and not from a flag
        captured at the start of the run. The checkpoint is shared per
        dataset (`<results>/<dataset>/intermediate.csv`): two concurrent
        annotations of the same dataset load the checkpoint before any
        flush and both would think they are "the first", writing a header in the
        middle of the file — a row that survives `drop_duplicates(text_id)` (its
        text_id is the string "text_id") and contaminates consensus and metrics.
        """
        # Lock: on cancellation, the write of a cancelled task may still be in progress
        with _CHECKPOINT_WRITE_LOCK, open(file_path, "a", newline="", encoding="utf-8") as f:
            df_chunk.to_csv(f, header=f.tell() == 0, index=False)

    async def _flush_buffer(self, buffer: list, file_path: Path) -> None:
        """
        Writes the buffer to the CSV in append mode and clears the buffer.

        The write happens in a separate thread (`asyncio.to_thread`) so as
        not to block the event loop.
        """
        # Copy + clear under the caller's lock to free the buffer
        # while the I/O happens in the background.
        df_chunk = pd.DataFrame(buffer.copy())
        buffer.clear()

        await asyncio.to_thread(self._append_chunk, df_chunk, file_path)

    async def _save_progress(self, buffer: list, file_path: Path) -> None:
        """Writes what is left in the buffer and saves the cache (end of the annotation or cancellation)"""
        if buffer:
            await self._flush_buffer(buffer, file_path)
        self.cache_manager.save()

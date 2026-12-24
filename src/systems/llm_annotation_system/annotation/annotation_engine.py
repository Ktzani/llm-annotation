"""
Annotation Engine - Annotation engine
"""

from typing import List, Dict, Optional
from loguru import logger
import asyncio
import httpx
import time

from src.systems.llm_annotation_system.core.llm_provider import LLMProvider
from src.systems.llm_annotation_system.core.cache_manager import CacheManager
from src.systems.llm_annotation_system.core.response_processor import ResponseProcessor
from src.systems.llm_annotation_system.annotation.execution_estrategy import ExecutionStrategy

from src.config.datasets_collected import DATASETS, LABEL_MEANINGS
from src.config.prompts import BASE_ANNOTATION_PROMPT, FEW_SHOT_PROMPT
from src.utils.get_text_id_from_text import get_text_id_from_text

class AnnotationEngine:
    """
    Annotation engine
    Responsibilities: annotate texts, manage repetitions, coordinate components
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        cache_manager: CacheManager,
        response_processor: ResponseProcessor,
        dataset_name: str,
        prompt_template: str = BASE_ANNOTATION_PROMPT,
        examples: Optional[List[Dict]] = None,
        candidates_by_text_id: Optional[Dict[str, List[int]]] = None,
    ):
        """
        Args:
            llm_provider: LLM provider
            cache_manager: Cache manager
            response_processor: Response processor
            candidates_by_text_id: Optional map text_id -> list of candidate
                classes (canonical indices) from Phase 1. When given, each
                text's prompt shows only those classes (Phase 2).
                When None (default), the behavior is identical to the baseline
                (all classes in the prompt).
        """
        self.llm_provider = llm_provider
        self.cache_manager = cache_manager
        self.response_processor = response_processor
        self.dataset_name = dataset_name
        self.candidates_by_text_id = candidates_by_text_id
        self._prompt_template = prompt_template
        logger.debug(f"AnnotationEngine inicializado para dataset: {dataset_name}")

        # Prepare the full template (baseline). Also fills self._categories_indexed,
        # reused to render per-text subsets in Phase 2.
        self.template = self._prepare_template(prompt_template, examples)
        logger.info("Template do prompt preparado")
        if self.candidates_by_text_id is not None:
            logger.info(
                f"Filtro de classes ATIVO: prompts por-texto com espaço reduzido "
                f"({len(self.candidates_by_text_id)} textos mapeados)"
            )
        
    async def _annotate_rep(
        self,
        chain: any,
        text: str,
        model: str,
        rep: int,
        use_cache: bool,
        template: Optional[str] = None,
        valid_categories: Optional[List[int]] = None,
    ) -> dict:
        try:

            # NOTE: the cache key does NOT include the Phase 1 candidates. Since the
            # cache is off in this flow, there is no collision. If the cache is
            # re-enabled together with the class filter, include here a
            # signature of the candidates (e.g. {"rep": rep, "cand": sorted(...)})
            # so the baseline response (all classes) is not reused.
            cache_key = self.cache_manager.get_key(model, text, {"rep": rep})

            if use_cache:
                cached = self.cache_manager.get(cache_key)
                if cached:
                    response = cached
                    logger.debug(f"{model} rep {rep+1}: cache hit")
                else:
                    response = await self._ainvoke_chain(chain, text, template)
                    self.cache_manager.set(cache_key, response)
                    logger.debug(f"{model} rep {rep+1}: cache miss")
            else:
                t0 = time.perf_counter()
                response = await self._ainvoke_chain(chain, text, template)
                t1 = time.perf_counter()
                print(f"{model}: langchain: {round(t1 - t0, 2)}")

            result = self.response_processor.extract_label_and_confidence(
                response, valid_categories=valid_categories
            )
            return result

        except Exception as e:
            logger.error(
                f"Erro em {model} rep {rep+1}: {str(e)}",
                exc_info=True
            )
            # Degrades to an invalid label (-1) instead of breaking the whole run.
            # Callers expect a dict {"label", "confidence"}; returning the
            # string "ERROR" made `a["label"]` blow up and killed the experiment.
            return {"label": -1, "confidence": None}
    
    async def annotate(
        self,
        text: str,
        model: str,
        llm: any,
        num_repetitions: int = 1,
        use_cache: bool = True,
        rep_strategy: ExecutionStrategy = ExecutionStrategy.SEQUENTIAL
    ) -> List[str]:
        """
        Annotates a text with multiple repetitions
        
        Args:
            text: Text to annotate
            model: Model name
            llm: LLM instance
            num_repetitions: Number of repetitions
            prompt_template: Prompt template
            examples: Few-shot examples
            use_cache: If True, uses the cache
            
        Returns:
            List of classifications
        """
        classifications = []

        # Resolves the Phase 1 candidates (or None = baseline) and the text's
        # template. All repetitions of this text share both (the
        # candidates do not change between repetitions).
        candidate_indices = self._resolve_candidates(text)
        template = (
            self.template
            if candidate_indices is None
            else self._template_for_indices(candidate_indices)
        )

        # Create chain
        if isinstance(llm, dict) and llm.get("provider") == "ollama":
            chain = llm
        else:
            chain = self.llm_provider.create_chain(
                llm=llm,
                template=template,
            )

        # ===============================
        # 🔁 SEQUENTIAL
        # ===============================
        if rep_strategy == ExecutionStrategy.SEQUENTIAL:
            for rep in range(num_repetitions):
                result = await self._annotate_rep(
                    chain, text, model, rep, use_cache, template, candidate_indices
                )
                classifications.append(result)
            return classifications

        # ===============================
        # 🚀 PARALLEL
        # ===============================
        elif rep_strategy == ExecutionStrategy.PARALLEL:
            tasks = [
                self._annotate_rep(
                    chain, text, model, rep, use_cache, template, candidate_indices
                )
                for rep in range(num_repetitions)
            ]
            return await asyncio.gather(*tasks)
        
        else: 
            raise ValueError(
                f"rep_strategy inválida: {rep_strategy}. "
                f"Use ExecutionStrategy.SEQUENTIAL ou ExecutionStrategy.PARALLEL."
            )
    
    def _prepare_template(
        self,
        prompt_template: str,
        examples: Optional[List[Dict]] = None
    ) -> str:
        """
        Prepares the prompt template with ALL the dataset categories (baseline).

        Also fills ``self._categories_indexed`` (canonical dict ``{idx: label}``),
        reused by ``_template_for_indices`` to render per-text class
        subsets in Phase 2.

        Args:
            prompt_template: Base template
            examples: Few-shot examples

        Returns:
            Formatted template (with ``{text}`` still as a placeholder)
        """
        self._categories_indexed = self._get_categories_indexed()
        description = DATASETS.get(self.dataset_name, {}).get("prompt", "Text")

        format_kwargs = {
            "description": description,
            "description_lower": description.lower(),
            "text": "{text}",
            "categories": self._render_categories_str(),
        }

        if prompt_template == FEW_SHOT_PROMPT:
            format_kwargs["examples"] = self._render_examples(examples)

        return prompt_template.format(**format_kwargs)

    def _render_examples(self, examples: Optional[List[Dict]]) -> str:
        """Renders the few-shot examples with the class code — the format requested in the answer"""
        if not examples:
            raise ValueError(
                "prompt_type='few_shot' exige 'annotation.few_shot_examples' no experimento "
                "(lista de {\"text\": ..., \"category\": ...})"
            )

        name_to_code = {
            str(label).strip().lower(): code
            for code, label in self._categories_indexed.items()
        }

        rendered = []
        for example in examples:
            category = str(example["category"]).strip()
            code = category if category in self._categories_indexed else name_to_code.get(category.lower())
            if code is None:
                raise ValueError(
                    f"Classe '{example['category']}' dos few_shot_examples não existe no dataset "
                    f"'{self.dataset_name}'. Classes: {self._categories_indexed}"
                )
            rendered.append(f"Text: {example['text']}\nCategory: {code}")

        return "\n\n".join(rendered)

    def _get_categories_indexed(self) -> Dict[str, str]:
        """
        Returns the dataset's canonical dict ``{idx: label}``, with the same
        precedence used historically: first ``LABEL_MEANINGS``; otherwise,
        enumerates the processor's category list.
        """
        if self.dataset_name in LABEL_MEANINGS:
            return LABEL_MEANINGS[self.dataset_name]

        if isinstance(self.response_processor.categories, list):
            return {
                str(i): cat for i, cat in enumerate(self.response_processor.categories)
            }

        return self.response_processor.categories

    def _render_categories_str(self, indices: Optional[List[int]] = None) -> str:
        """
        Renders the ``{categories}`` block as ``- idx: label`` lines.

        Args:
            indices: If None, renders ALL classes (baseline). If given,
                renders only that subset of canonical indices, sorted
                by ascending index — a neutral order that keeps the original
                indices and does NOT reveal the Phase 1 classifier's ranking.
        """
        items = list(self._categories_indexed.items())

        if indices is not None:
            wanted = {str(i) for i in indices}
            items = [(idx, label) for idx, label in items if idx in wanted]
            items.sort(key=lambda kv: int(kv[0]))  # ascending canonical order (neutral)

        return "\n".join([f"- {idx}: {label}" for idx, label in items])

    def _template_for_indices(self, indices: List[int]) -> str:
        """
        Builds a per-text template showing only the ``indices`` classes.

        Keeps the same prompt style and the same class descriptions as the
        baseline — the only difference is the size of the category list.
        """
        if self._prompt_template == FEW_SHOT_PROMPT:
            raise ValueError(
                "Filtro de classes por-texto é incompatível com FEW_SHOT_PROMPT: "
                "o LLM deve permanecer zero-shot em relação aos dados anotados."
            )

        categories_str = self._render_categories_str(indices)
        description = DATASETS.get(self.dataset_name, {}).get("prompt", "Text")
        return self._prompt_template.format(
            description=description,
            description_lower=description.lower(),
            text="{text}",
            categories=categories_str,
        )

    def _resolve_candidates(self, text: str) -> Optional[List[int]]:
        """
        Returns the Phase 1 candidate classes for a text, or None when the
        filter is off or the text has no mapped candidates (falls back
        to all classes).
        """
        if self.candidates_by_text_id is None:
            return None

        text_id = get_text_id_from_text(text)
        indices = self.candidates_by_text_id.get(text_id)

        if not indices:
            logger.warning(
                f"Sem candidatas para text_id={text_id[:8]}… — usando todas as classes"
            )
            return None

        return indices

    def _resolve_template(self, text: str) -> str:
        """
        Picks the template for a text: the full one (baseline) or one reduced
        to the Phase 1 candidates, when ``candidates_by_text_id`` is active.
        """
        indices = self._resolve_candidates(text)
        if indices is None:
            return self.template
        return self._template_for_indices(indices)
    
    def _invoke_chain(self, chain: any, text: str) -> str:
        """
        Invokes the chain and returns the response
        
        Args:
            chain: Configured chain
            text: Text to annotate
            
        Returns:
            LLM response
        """
        return chain.invoke({"text": text})
    
    async def _ainvoke_chain(self, chain: any, text: str, template: Optional[str] = None) -> dict:
        # Per-text template (Phase 2) when given; otherwise the full one (baseline).
        template = template if template is not None else self.template

        # -----------------------------
        # OLLAMA VIA API (direct httpx)
        # -----------------------------
        if isinstance(chain, dict) and chain.get("provider") == "ollama":

            prompt = template.format(text=text)

            payload = {
                "model": chain["model_name"],
                "prompt": prompt,
                "options": {**chain.get("params", {})},
                "logprobs": chain.get("logprobs", True),
                "stream": False,
                "keep_alive": chain.get("keep_alive", None)
            }

            try:
                r = await self.llm_provider.client.post(
                    f"{chain['base_url']}/api/generate",
                    json=payload
                )

                r.raise_for_status()

                data = r.json()

                return {
                    "content": data.get("response"),
                    "thinking": data.get("thinking"),
                    "logprobs": data.get("logprobs")
                }

            except httpx.HTTPStatusError as e:
                logger.error(f"Ollama HTTP error: {e.response.status_code}")
                logger.error(f"Response text: {e.response.text}")
                raise

            except httpx.RequestError as e:
                logger.error(f"Request error while calling Ollama: {e}")
                raise

            except Exception:
                logger.exception("Unexpected error calling Ollama")
                raise

        # -----------------------------
        # LANGCHAIN (GROQ / HF / CHATOLLAMA)
        # -----------------------------
        response = await chain.ainvoke({"text": text})

        return {
            "content": response.content,
            "thinking": response.response_metadata.get("thinking"),
            "logprobs": response.response_metadata.get("logprobs"),
        }

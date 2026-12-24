"""
Binary Annotation Engine - Binary annotation engine (one yes/no question per class)
"""

from typing import Dict, List
from loguru import logger
import re
import time

from src.systems.llm_annotation_system.core.llm_provider import LLMProvider
from src.systems.llm_annotation_system.core.cache_manager import CacheManager
from src.systems.llm_annotation_system.annotation.annotation_engine import AnnotationEngine
from src.systems.llm_annotation_system.core.binary_response_processor import BinaryResponseProcessor

from src.config.datasets_collected import DATASETS
from src.config.prompts import BINARY_CLASS_PROMPT


class BinaryAnnotationEngine(AnnotationEngine):
    """
    Binary annotation engine
    Responsibilities: build each class's prompt and ask the LLM whether the text belongs to it
    """

    _PLACEHOLDER = re.compile(r"\{(\w+)\}")
    _TEXT_SLOT = "<<__TEXT_SLOT__>>"

    def __init__(
        self,
        llm_provider: LLMProvider,
        cache_manager: CacheManager,
        response_processor: BinaryResponseProcessor,
        dataset_name: str,
        class_prompts: Dict,
        prompt_template: str = BINARY_CLASS_PROMPT,
    ):
        """
        Args:
            class_prompts: {class code or name: ClassPrompt}, one entry per dataset class
            prompt_template: Template for classes described by description/examples
        """
        # The parent class fills self._categories_indexed (its multiclass template is not used here)
        super().__init__(llm_provider, cache_manager, response_processor, dataset_name)

        self.class_names = {int(code): name for code, name in self._categories_indexed.items()}
        self.class_templates = self._prepare_class_templates(class_prompts, prompt_template)
        logger.info(f"Templates binários preparados: {len(self.class_templates)} classes")

    async def annotate(self, text: str, class_code: int, model: str, llm: any) -> dict:
        """Asks the LLM whether the text belongs to the class (one call, no cache or repetitions)"""
        template = self.class_templates[class_code]

        if isinstance(llm, dict) and llm.get("provider") == "ollama":
            chain = llm
        else:
            chain = self.llm_provider.create_chain(llm=llm, template=template)

        try:
            t0 = time.perf_counter()
            response = await self._ainvoke_chain(chain, text, template)
            t1 = time.perf_counter()
            print(f"{model}: langchain: {round(t1 - t0, 2)}")
            
            return self.response_processor.extract_label_and_confidence(response)
        except Exception as e:
            # Degrades to an invalid answer (-1) instead of breaking the whole run
            logger.error(f"Erro em {model} classe {class_code}: {str(e)}", exc_info=True)
            return {"label": -1, "confidence": None}

    def _prepare_class_templates(self, class_prompts: Dict, prompt_template: str) -> Dict[int, str]:
        """One template per dataset class (with {text} still as a placeholder)"""
        name_to_code = {str(name).strip().lower(): code for code, name in self.class_names.items()}

        by_code = {}
        for key, class_prompt in class_prompts.items():
            key = str(key).strip()
            code = int(key) if key.lstrip("-").isdigit() and int(key) in self.class_names else name_to_code.get(key.lower())
            if code is None:
                raise ValueError(
                    f"Classe '{key}' do class_prompts não existe no dataset '{self.dataset_name}'. "
                    f"Classes: {self.class_names}"
                )
            if code in by_code:
                raise ValueError(f"Classe {code} ({self.class_names[code]}) aparece duas vezes no class_prompts")
            by_code[code] = class_prompt

        missing = [f"{code}: {name}" for code, name in self.class_names.items() if code not in by_code]
        if missing:
            raise ValueError(f"class_prompts sem prompt para {len(missing)} classe(s): {missing}")

        return {code: self._render_class_template(code, by_code[code], prompt_template) for code in self.class_names}

    def _render_class_template(self, code: int, class_prompt, prompt_template: str) -> str:
        """Fills the markers with the class data; the rest of the text (including JSON braces) stays literal"""
        description = DATASETS.get(self.dataset_name, {}).get("prompt", "Text")
        values = {
            "description": description,
            "description_lower": description.lower(),
            "class_code": str(code),
            "class_name": str(self.class_names[code]),
            "class_description": class_prompt.description or "",
            "examples": self._render_binary_examples(class_prompt.examples),
        }

        def fill(match: re.Match) -> str:
            name = match.group(1)
            if name == "text":
                return self._TEXT_SLOT
            if name not in values:
                raise ValueError(
                    f"Prompt da classe {code} ({self.class_names[code]}) com marcador inválido: {{{name}}}. "
                    f"Marcadores disponíveis: {sorted(['text', *values])}"
                )
            return values[name]

        rendered = self._PLACEHOLDER.sub(fill, class_prompt.prompt or prompt_template)
        if self._TEXT_SLOT not in rendered:
            raise ValueError(f"Prompt da classe {code} ({self.class_names[code]}) sem o marcador {{text}}")

        # Only {text} stays a ChatPromptTemplate variable: the other braces become literals
        return rendered.replace("{", "{{").replace("}", "}}").replace(self._TEXT_SLOT, "{text}")

    def _render_binary_examples(self, examples: List) -> str:
        """One example per line: the text as written or 'Mensagem: ... → Resposta: ...'"""
        return "\n".join(
            f"- {example}" if isinstance(example, str) else f"- Mensagem: {example.text} → Resposta: {example.answer}"
            for example in examples
        )

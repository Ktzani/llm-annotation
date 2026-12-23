"""Thinking: a anotação binária o desliga (binary_params de llms.py); a multiclasse mantém o padrão do modelo"""

from langchain_core.messages import HumanMessage

from src.api.schemas.binary_annotation_experiment.experiment import BinaryAnnotationRequest
from src.systems.llm_annotation_system.annotation.llm_annotator import LLMAnnotator
from src.systems.llm_annotation_system.binary_annotation.binary_llm_annotator import BinaryLLMAnnotator

MODELS = ["qwen3-8b", "deepseek-r1-8b", "mistral-7b"]
CATEGORIES = [0, 1, 2]


def think(llm):
    """Valor de think que o ChatOllama manda ao Ollama (None = padrão do modelo)"""
    return llm._chat_params([HumanMessage("oi")])["think"]


def test_multiclass_keeps_model_default(tmp_path):
    annotator = LLMAnnotator("exemplo_tickets", MODELS, CATEGORIES, cache_dir=str(tmp_path), results_dir=str(tmp_path))
    assert [think(annotator.llms[m]) for m in MODELS] == [None, None, None]


def test_binary_turns_thinking_off_only_where_configured(tmp_path):
    prompts = BinaryAnnotationRequest(
        dataset_name="exemplo_tickets", models=MODELS, class_prompts={str(c): "Classe? {text}" for c in CATEGORIES}
    ).class_prompts
    annotator = BinaryLLMAnnotator("exemplo_tickets", MODELS, CATEGORIES, prompts,
                                   cache_dir=str(tmp_path), results_dir=str(tmp_path))
    assert [think(annotator.llms[m]) for m in MODELS] == [False, False, None]

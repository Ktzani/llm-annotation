"""
LLM Provider - Manages initialization of and communication with LLMs
"""

import os
from typing import Dict, Any, Optional
from loguru import logger
from dotenv import load_dotenv
import httpx

# LangChain imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Providers actually used
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

try:
    from langchain_huggingface import ChatHuggingFace
    from langchain_huggingface import HuggingFaceEndpoint
except ImportError:
    ChatHuggingFace = None
    HuggingFaceEndpoint = None

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None

from src.config.llms import LLM_CONFIGS, PROVIDER_CONFIGS

class LLMProvider:
    """
    Manages LLM providers
    Responsibilities: initialization, API key configuration, chain creation
    """

    def __init__(self, keep_alive: int | str | None = None):
        load_dotenv()
        self._setup_api_keys()
        logger.debug("LLMProvider inicializado")

        self.client = httpx.AsyncClient(timeout=180)
        self.keep_alive = keep_alive

    def _setup_api_keys(self):
        """Configures API keys from the environment or parameters"""
    
        expected_keys = {
            'huggingface': 'HUGGINGFACEHUB_API_TOKEN',
            'groq': 'GROQ_API_KEY',
        }

        for provider, env_var in expected_keys.items():
            if os.getenv(env_var):
                logger.debug(f"API key encontrada para provider: {provider}")
                
    def _validate_required_keys(self, provider: str):
        required = {
            "huggingface": "HUGGINGFACEHUB_API_TOKEN",
            "groq": "GROQ_API_KEY",
        }

        env = required.get(provider)
        if env and not os.getenv(env):
            raise RuntimeError(f"Missing API key: {env}")
        
    def initialize_llm(self, model: str) -> Any:
        """
        Initializes an LLM
        
        Args:
            model: Model name
            
        Returns:
            Initialized LLM instance
        """
        if model not in LLM_CONFIGS:
            raise ValueError(f"Modelo '{model}' não configurado")

        config = LLM_CONFIGS[model]
        provider = config["provider"]
        model_name = config["model_name"]
        params = config.get("params", {})

        logger.debug(f"Inicializando {model} (provider: {provider})")
        
        # validates the API key BEFORE instantiating
        self._validate_required_keys(provider)

        try:
            return self._create_llm_instance(provider, model_name, params, config.get("load_params"))
        except Exception as e:
            logger.error(f"Erro ao inicializar {model}: {e}")
            raise

    def _create_llm_instance(
        self,
        provider: str,
        model_name: str,
        params: Dict,
        load_params: Optional[Dict] = None,
    ) -> Any:
        """
        Creates an LLM instance based on the provider

        Args:
            load_params: weight loading kwargs ("transformers" provider only)
        """

        # ------------------------------------------------------
        # OLLAMA (Local Models)
        # ------------------------------------------------------
        if provider == "ollama":

            ollama_allowed = {
                "temperature",
                "num_predict",
                "top_p",
                "top_k",
                "stop",
                "reasoning",
            }

            ollama_params = self._filter_explicit_params(params, ollama_allowed)

            return ChatOllama(
                model=model_name,
                base_url=PROVIDER_CONFIGS["ollama"]["base_url"],
                keep_alive=self.keep_alive,
                logprobs=False,
                **ollama_params
            )

        # ------------------------------------------------------
        # TRANSFORMERS (HF models running LOCALLY)
        # ------------------------------------------------------
        elif provider == "transformers":
            # Lazy import: only loads torch/transformers when used
            from src.systems.llm_annotation_system.core.transformers_chat_model import TransformersChatModel

            transformers_allowed = {
                "max_new_tokens",
                "temperature",
                "top_p",
                "top_k",
                "do_sample",
                "repetition_penalty",
            }

            transformers_params = self._filter_explicit_params(params, transformers_allowed)

            return TransformersChatModel(
                model_name=model_name,
                generation_params=transformers_params,
                load_params=load_params or {},
            )

        # ------------------------------------------------------
        # HUGGINGFACE HUB (inference API - uses credits)
        # ------------------------------------------------------
        elif provider == "huggingface":
            if ChatHuggingFace is None or HuggingFaceEndpoint is None:
                raise ImportError("langchain-huggingface não instalado")
            
            hf_allowed = {
                "max_new_tokens",
                "temperature",
                "top_p",
                "top_k",
                "do_sample",
                "repetition_penalty",
            }

            hf_params = self._filter_explicit_params(params, hf_allowed)
        
            endpoint = HuggingFaceEndpoint(
                repo_id=model_name,
                task="chat-completion",
                huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN"),
                **hf_params
            )
        
            return ChatHuggingFace(llm=endpoint)

        # ------------------------------------------------------
        # GROQ (ultra fast)
        # ------------------------------------------------------
        elif provider == "groq":
            if ChatGroq is None:
                raise ImportError("langchain-groq não instalado")
            
            groq_allowed = {"temperature", "max_tokens", "top_p", "stop"}

            groq_params = self._filter_explicit_params(params, groq_allowed)

            return ChatGroq(
                model=model_name,
                **groq_params
            )

        else:
            raise ValueError(f"Provider '{provider}' não suportado")
        
    def _filter_explicit_params(self, params: Dict[str, Any], allowed: set) -> Dict[str, Any]:
        """
        Returns only parameters that are explicitly set
        and supported by the provider
        """
        if not params:
            return {}

        return {
            k: v
            for k, v in params.items()
            if k in allowed and v is not None
        }


    def create_chain(self, llm: Any, template: str):
        """
        Creates a LangChain chain
        
        Args:
            llm: LLM instance
            template: Prompt template
            variables: Template variables
            
        Returns:
            Configured chain
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | llm 
        return chain

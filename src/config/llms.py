"""
Configurações de LLMs - Apenas Open-Source
"""

# =============================================================================
# CONFIGURAÇÕES DE LLMs - OPEN-SOURCE (Atualizado 2025)
# =============================================================================

LLM_CONFIGS = {
    # -------- Meta Llama --------
    "llama2-7b": {
        "provider": "ollama",
        "model_name": "llama2:7b",
        "description": "Meta LLaMA 2 7B - Modelo clássico, estável e bem testado",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0.0, "num_predict": 100},
            "alt2": {"temperature": 0.3, "num_predict": 100},
            "alt3": {"temperature": 0.6, "num_predict": 150},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull llama2:7b"
    },
    
    "llama3-70b": {
        "provider": "ollama",
        "model_name": "llama3:70b",
        "description": "Meta Llama 3 70B - Melhor modelo open-source da Meta (2024)",
        "params": {"temperature": 0.0, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.0, "num_predict": 100},
            "alt2": {"temperature": 0.3, "num_predict": 100},
            "alt3": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~40GB RAM",
        "download": "ollama pull llama3:70b"
    },

    "llama3-8b": {
        "provider": "ollama",
        "model_name": "llama3:8b",
        "description": "Meta Llama 3 8B - Rápido e eficiente",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0.0, "num_predict": 100},
            "alt2": {"temperature": 0.3, "num_predict": 100},
            "alt3": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull llama3:8b"
    },
    "llama3.1-8b": {
        "provider": "ollama",
        "model_name": "llama3.1:8b",
        "description": "Llama 3.1 8B - Melhor modelo 8B da Meta (2025)",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0, "num_predict": 10},
            "alt2": {"temperature": 0.4, "num_predict": 150},
            "alt3": {"temperature": 0.7, "num_predict": 150},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull llama3.1:8b"
    },
    "llama3.1-8b-hf": {
        "provider": "transformers",
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "description": "Llama 3.1 8B Instruct - HuggingFace via Transformers local (sem reasoning)",
        "params": {
            "temperature": 0.0,
            "max_new_tokens": 100,
            "do_sample": False
        },
        "alternative_params": {
            "alt1": {"temperature": 0.0, "max_new_tokens": 100, "do_sample": False},
            "alt2": {"temperature": 0.2, "max_new_tokens": 100, "do_sample": False},
            "alt3": {"temperature": 0.4, "max_new_tokens": 100, "do_sample": False},
        },
        "requirements": "~16GB VRAM (bf16) | modelo gated: requer HF token para baixar os pesos",
        "download": "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct"
    },

    "llama3.1-70b": {
        "provider": "ollama",
        "model_name": "llama3.1:70b",
        "description": "Llama 3.1 70B - Muito forte em tasks complexas",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 150},
            "alt2": {"temperature": 0.7, "num_predict": 200},
        },
        "requirements": "~40GB RAM",
        "download": "ollama pull llama3.1:70b"
    },

    # -------- Mistral --------
    "mistral-7b": {
        "provider": "ollama",
        "model_name": "mistral:7b",
        "description": "Mistral 7B - Ótimo custo-benefício",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0, "num_predict": 100},
            "alt2": {"temperature": 0.3, "num_predict": 100},
            "alt3": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull mistral:7b"
    },

    "mixtral-8x7b": {
        "provider": "ollama",
        "model_name": "mixtral:8x7b",
        "description": "Mixtral 8x7B MoE - Muito poderoso",
        "params": {"temperature": 0.0, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.3, "num_predict": 100},
            "alt2": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~48GB RAM",
        "download": "ollama pull mixtral:8x7b"
    },
    
    "mistral-nemo-12b": {
        "provider": "ollama",
        "model_name": "mistral-nemo:12b",
        "description": "Mistral Nemo 12B - Muito forte e eficiente",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 120},
            "alt2": {"temperature": 0.7, "num_predict": 150},
        },
        "requirements": "~12GB RAM",
        "download": "ollama pull mistral-nemo:12b"
    },

    # -------- Gemma --------
    "gemma-7b": {
        "provider": "ollama",
        "model_name": "gemma:7b",
        "description": "Google Gemma 7B - Leve e rápido",
        "params": {"temperature": 0.0, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.3, "num_predict": 100},
            "alt2": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull gemma:7b"
    },
    
    "gemma2-9b": {
        "provider": "ollama",
        "model_name": "gemma2:9b",
        "description": "Gemma 2 9B - Forte, leve e rápido",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 120},
            "alt2": {"temperature": 0.7, "num_predict": 150},
        },
        "requirements": "~10GB RAM",
        "download": "ollama pull gemma2:9b"
    },

    "gemma2-27b": {
        "provider": "ollama",
        "model_name": "gemma2:27b",
        "description": "Gemma 2 27B - Ótimo custo/benefício",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 120},
            "alt2": {"temperature": 0.7, "num_predict": 200},
        },
        "requirements": "~30GB RAM",
        "download": "ollama pull gemma2:27b"
    },
    "gemma3-4b": {
        "provider": "ollama",
        "model_name": "gemma3:4b",
        "description": "Gemma 3 4B - Ótimo custo/benefício",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0, "num_predict": 10},
            "alt2": {"temperature": 0.4, "num_predict": 120},
            "alt3": {"temperature": 0.7, "num_predict": 200},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull gemma3:4b"
    },

    "gemma4-12b": {
        "provider": "ollama",
        "model_name": "gemma4:12b",
        "description": "Gemma 4 12B - Raciocínio explícito, família distinta das outras duas",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0.2, "num_predict": 4096, "reasoning": True},
            "alt2": {"temperature": 0.4, "num_predict": 4096, "reasoning": True},
            "alt3": {"temperature": 0.7, "num_predict": 4096, "reasoning": True},
        },
        "requirements": "~12GB RAM",
        "download": "ollama pull gemma4:12b"
    },

    # -------- IBM Granite --------
    "granite4.1-8b": {
        "provider": "ollama",
        "model_name": "granite4.1:8b",
        "description": "IBM Granite 4.1 8B - Denso, Apache 2.0, sem modo de raciocínio",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0, "num_predict": 10},
            "alt2": {"temperature": 0.4, "num_predict": 150},
            "alt3": {"temperature": 0.7, "num_predict": 150},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull granite4.1:8b"
    },
    "granite4.2-8b": {
        "provider": "ollama",
        "model_name": "granite4.2:8b",
        "description": "Granite 4.2 8B - IBM, dense, sucessor do 4.1 (thinking desligado)",
        "params": {"reasoning": False},
        "alternative_params": {
            "alt1": {"temperature": 0.2, "num_predict": 4096, "reasoning": False},
            "alt2": {"temperature": 0.4, "num_predict": 4096, "reasoning": False},
            "alt3": {"temperature": 0.7, "num_predict": 4096, "reasoning": False},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull granite4.2:8b"
    },

    # -------- Phi-3 Mini --------
    "phi3-mini": {
        "provider": "ollama",
        "model_name": "phi3:mini",
        "description": "Microsoft Phi-3 Mini - Super eficiente",
        "params": {"temperature": 0.0, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.3, "num_predict": 100},
            "alt2": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~4GB RAM",
        "download": "ollama pull phi3:mini"
    },
    "phi3.5-mini": {
        "provider": "ollama",
        "model_name": "phi3.5:mini",
        "description": "Phi-3.5 Mini - Excelente em CPU",
        "params": {"temperature": 0.2, "num_predict": 80},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 100},
            "alt2": {"temperature": 0.7, "num_predict": 120},
        },
        "requirements": "~4GB RAM",
        "download": "ollama pull phi3.5:mini"
    },

    "phi3.5-medium": {
        "provider": "ollama",
        "model_name": "phi3.5:medium",
        "description": "Phi-3.5 Medium - Melhor modelo leve da Microsoft",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 120},
            "alt2": {"temperature": 0.7, "num_predict": 150},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull phi3.5:medium"
    },

    # ======================== DEEPSEEK (R1 & V3) =============================

    "deepseek-r1-8b": {
        "provider": "ollama",
        "model_name": "deepseek-r1:8b",
        "description": "DeepSeek R1 8B - Raciocínio muito acima da média",
        "params": {},
        "binary_params": {"reasoning": False},  # Só a anotação binária: thinking desligado (o multiclasse usa o padrão do modelo)
        "alternative_params": {
            "alt1": {"temperature": 0, "num_predict": 4096},
            "alt2": {"temperature": 0.5, "num_predict": 4096},  # mais criativo
            "alt3": {"temperature": 0.8, "num_predict": 4096},  # brainstorming
        },
        "requirements": "~10GB RAM",
        "download": "ollama pull deepseek-r1:8b"
    },

    "deepseek-r1-14b": {
        "provider": "ollama",
        "model_name": "deepseek-r1:14b",
        "description": "DeepSeek R1 14B - Melhor custo/benefício para reasoning",
        "params": {"temperature": 0.2, "num_predict": 120},
        "alternative_params": {
            "alt1": {"temperature": 0.5, "num_predict": 150},
            "alt2": {"temperature": 0.8, "num_predict": 200},
        },
        "requirements": "~18GB RAM",
        "download": "ollama pull deepseek-r1:14b"
    },

    "deepseek-v3": {
        "provider": "ollama",
        "model_name": "deepseek-v3",
        "description": "DeepSeek V3 - Um dos melhores modelos open-source do mundo",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.2, "num_predict": 100},
            "alt2": {"temperature": 0.4, "num_predict": 150},
            "alt3": {"temperature": 0.8, "num_predict": 200},
        },
        "requirements": "~16GB RAM (quantizado)",
        "download": "ollama pull deepseek-v3"
    },
    "deepseek-r1-distill-llama-8b": {
        "provider": "transformers",
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "description": (
            "DeepSeek R1 Distill Llama 8B - "
            "Modelo com forte capacidade de reasoning, "
            "destilado do R1 original usando Llama 8B"
        ),
        "params": {"max_new_tokens": 1024},
        "alternative_params": {
            "alt1": {
                "temperature": 0.0,
                "max_new_tokens": 1024,
                "do_sample": False
            },
            "alt2": {
                "temperature": 0.3,
                "max_new_tokens": 1024,
                "do_sample": True
            },
            "alt3": {
                "temperature": 0.6,
                "max_new_tokens": 2048,
                "do_sample": True
            },
        },
        "requirements": "~16GB VRAM (bf16)",
        "download": "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    },

    # ============================= QWEn ================================
    "qwen2-7b": {
        "provider": "ollama",
        "model_name": "qwen2:7b",
        "description": "Qwen 2 7B - Excelente para português",
        "params": {"temperature": 0.0, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.3, "num_predict": 100},
            "alt2": {"temperature": 0.5, "num_predict": 100},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull qwen2:7b"
    },

    "qwen2.5-7b": {
        "provider": "ollama",
        "model_name": "qwen2.5:7b",
        "description": "Qwen 2.5 7B - Melhor modelo pequeno para PT-BR (2025)",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 100},
            "alt2": {"temperature": 0.7, "num_predict": 150},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull qwen2.5:7b"
    },

    "qwen2.5-32b": {
        "provider": "ollama",
        "model_name": "qwen2.5:32b",
        "description": "Qwen 2.5 32B - Um dos melhores OSS do mundo",
        "params": {"temperature": 0.2, "num_predict": 100},
        "alternative_params": {
            "alt1": {"temperature": 0.4, "num_predict": 150},
            "alt2": {"temperature": 0.7, "num_predict": 200},
        },
        "requirements": "~40GB RAM",
        "download": "ollama pull qwen2.5:32b"
    },
    "qwen3-8b": {
        "provider": "ollama",
        "model_name": "qwen3:8b",
        "description": "Qwen 3 8B - Novo modelo com melhorias significativas",
        "params": {},
        "binary_params": {"reasoning": False},  # Só a anotação binária: thinking desligado (o multiclasse usa o padrão do modelo)
        "alternative_params": {
            "alt1": {"temperature": 0.2, "num_predict": 4096},
            "alt2": {"temperature": 0.4, "num_predict": 4096},
            "alt3": {"temperature": 0.7, "num_predict": 4096},
        },
        "requirements": "~8GB RAM",
        "download": "ollama pull qwen3:8b"
    
    },
    "qwen3.5-9b": {
        "provider": "ollama",
        "model_name": "qwen3.5:9b",
        "description": "Qwen 3.5 9B - Sucessor direto do Qwen 3 8B",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0.2, "num_predict": 4096, "reasoning": True},
            "alt2": {"temperature": 0.4, "num_predict": 4096, "reasoning": True},
            "alt3": {"temperature": 0.7, "num_predict": 4096, "reasoning": True},
        },
        "requirements": "~10GB RAM",
        "download": "ollama pull qwen3.5:9b"
    },
    
    "bloomz": {
        "provider": "transformers",
        "model_name": "bigscience/bloomz",
        "description": (
            "BLOOMZ - Família de modelos BLOOM finetunados em tarefas "
            "multilingues e de instrução, capazes de seguir prompts em "
            "diversas línguas zero-shot (incluindo português) 🧠🌍"
        ),
        "params": {},
        "alternative_params": {
            "alt1": {
                "temperature": 0,
                "max_new_tokens": 256,
                "do_sample": False
            },
            "alt2": {
                "temperature": 0.3,
                "max_new_tokens": 256,
                "do_sample": False
            },
            "alt3": {
                "temperature": 0.5,
                "max_new_tokens": 512,
                "do_sample": True
            },
        },
        "requirements": "~350GB VRAM (176B) - inviável localmente; para rodar, troque model_name por 'bigscience/bloomz-7b1'",
        "download": "https://huggingface.co/bigscience/bloomz"
    },
    "ornith-1.5-9b": {
        "provider": "ollama",
        "model_name": "ornith-1.5:9b",
        "description": "Ornith 1.5 9B - Fine-tune do Qwen 3.5 9B via self-improvement (arch qwen35)",
        "params": {},
        "alternative_params": {
            "alt1": {"temperature": 0.2, "num_predict": 4096, "reasoning": True},
            "alt2": {"temperature": 0.4, "num_predict": 4096, "reasoning": True},
            "alt3": {"temperature": 0.7, "num_predict": 4096, "reasoning": True},
        },
        "requirements": "~10GB RAM",
        "download": "ollama pull ornith-1.5:9b"
    },
}


# ============================================================================
# CONFIGURAÇÕES DE PROVIDERS
# ============================================================================

PROVIDER_CONFIGS = {
    "ollama": {
        "provider_name": "Ollama",
        "base_url": "http://localhost:11434",
        "install": "https://ollama.ai/download",
        "free": True,
        "privacy": "100% local",
    },
    
    "groq": {
        "provider_name": "Groq",
        "api_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "speed": "Muito rápido (300+ tokens/s)",
        "free_tier": True,
        "get_key": "https://console.groq.com/keys",
    },
    
    "transformers": {
        "provider_name": "HuggingFace Transformers (local)",
        "hub_url": "https://huggingface.co/models",
        "api_key_env": "HUGGINGFACEHUB_API_TOKEN",  # só para baixar modelos gated
        "free": True,
        "privacy": "100% local (pesos em cache no HF_HOME)",
        # "load_params" opcional por modelo (kwargs do from_pretrained)
    },

    # Consome créditos do HF - prefira "transformers"
    "huggingface": {
        "provider_name": "HuggingFace Inference API",
        "api_url": "https://huggingface.co/models",
        "api_key_env": "HUGGINGFACE_API_KEY",
        "free_tier": True,
        "get_key": "https://huggingface.co/settings/tokens",
    },
}

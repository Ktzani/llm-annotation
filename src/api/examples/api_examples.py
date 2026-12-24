"""
API client usage examples
"""

import requests
import time
import json
from typing import Dict, Any

# =============================================================================
# CONFIGURATION
# =============================================================================

API_BASE_URL = "http://localhost:8000"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def pretty_print(data: Dict[Any, Any]):
    """Pretty-prints JSON"""
    print(json.dumps(data, indent=2, default=str))

def wait_for_anotacao(annotation_id: str, check_interval: int = 5, timeout: int = 3600):
    """
    Waits for an annotation to complete
    
    Args:
        annotation_id: Annotation ID
        check_interval: Interval between checks (seconds)
        timeout: Maximum timeout (seconds)
    """
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        response = requests.get(f"{API_BASE_URL}/annotation/{annotation_id}")
        
        if response.status_code != 200:
            print(f"Erro ao verificar status: {response.status_code}")
            return None
        
        status_data = response.json()
        status = status_data["status"]
        progress = status_data.get("progress", 0.0)
        message = status_data.get("message", "")
        
        print(f"Status: {status} | Progresso: {progress:.1%} | {message}")
        
        if status == "completed":
            print("\n✓ Anotação concluída!")
            return status_data
        elif status == "failed":
            print(f"\n✗ Anotação falhou: {message}")
            return status_data
        
        time.sleep(check_interval)
    
    print(f"\n⚠ Timeout após {timeout} segundos")
    return None

# =============================================================================
# EXAMPLE 1: BASIC EXPERIMENT
# =============================================================================

def exemplo_basico():
    """Basic experiment with minimal configuration"""
    print("=" * 70)
    print("EXEMPLO 1: EXPERIMENTO BÁSICO")
    print("=" * 70)
    
    config = {
        "dataset_name": "sst2",
        "models": ["gemma3-4b"],
        "dataset_config": {
            "sample_size": 10,
        }
    }
    
    print("\nCriando anotação...")
    response = requests.post(f"{API_BASE_URL}/annotation", json=config)
    
    if response.status_code == 200:
        data = response.json()
        annotation_id = data["annotation_id"]
        print(f"Anotação criada: {annotation_id}")
        
        # Wait for completion
        result = wait_for_anotacao(annotation_id)
        
        if result and result["status"] == "completed":
            print("\nResultados:")
            pretty_print(result.get("results", {}))
    else:
        print(f"Erro: {response.status_code}")
        print(response.text)

# =============================================================================
# EXAMPLE 2: ADVANCED EXPERIMENT
# =============================================================================

def exemplo_avancado():
    """Advanced experiment with multiple models and repetitions"""
    print("\n" + "=" * 70)
    print("EXEMPLO 2: EXPERIMENTO AVANÇADO")
    print("=" * 70)
    
    config = {
        "dataset_name": "sst2",
        "models": ["gemma3-4b", "mistral-7b"],

        "dataset_config": {
            "sample_size": 50,
            "random_state": 42
        },

        "annotation": {
            "num_repetitions_per_llm": 1,
            "model_strategy": "parallel",
            "rep_strategy": "parallel"
        },

        "cache": {
            "enabled": False
        },

        "results": {
            "save_intermediate": True
        }
    }
    
    print("\nConfiguração:")
    pretty_print(config)
    
    print("\nCriando anotação...")
    response = requests.post(f"{API_BASE_URL}/annotation", json=config)
    
    if response.status_code == 200:
        data = response.json()
        annotation_id = data["annotation_id"]
        print(f"Anotação criada: {annotation_id}")
        
        result = wait_for_anotacao(annotation_id, check_interval=10)
        
        if result and result["status"] == "completed":
            print("\nResultados:")
            pretty_print(result.get("results", {}))
    else:
        print(f"Erro: {response.status_code}")
        print(response.text)

# =============================================================================
# EXAMPLE 3: CUSTOM PROMPT
# =============================================================================

def exemplo_prompt_customizado():
    """Experiment with a custom prompt"""
    print("\n" + "=" * 70)
    print("EXEMPLO 3: PROMPT CUSTOMIZADO")
    print("=" * 70)
    
    custom_prompt = """Analise o seguinte texto e classifique o sentimento.

Texto: {text}

Categorias possíveis: {categories}

Sua resposta deve ser APENAS uma das categorias acima, sem explicações adicionais.

Resposta:"""
    
    config = {
        "dataset_name": "sst2",
        "models": ["gemma3-4b"],
        "custom_prompt": custom_prompt,
        "dataset_config": {
            "sample_size": 20
        }
    }
    
    print("\nPrompt customizado:")
    print(custom_prompt)
    
    print("\nCriando anotação...")
    response = requests.post(f"{API_BASE_URL}/annotation", json=config)
    
    if response.status_code == 200:
        data = response.json()
        annotation_id = data["annotation_id"]
        print(f"Anotação criada: {annotation_id}")
        
        result = wait_for_anotacao(annotation_id)
        
        if result and result["status"] == "completed":
            print("\nResultados:")
            pretty_print(result.get("results", {}))
    else:
        print(f"Erro: {response.status_code}")
        print(response.text)

# =============================================================================
# EXAMPLE 4: LIST AND MONITOR ANNOTATIONS
# =============================================================================

def exemplo_listar_anotacoes():
    """Lists all annotations"""
    print("\n" + "=" * 70)
    print("EXEMPLO 4: LISTAR ANOTAÇÕES")
    print("=" * 70)
    
    response = requests.get(f"{API_BASE_URL}/annotation")
    
    if response.status_code == 200:
        data = response.json()
        print(f"\nTotal de anotações: {data['total']}\n")
        
        for exp in data['annotations']:
            print(f"ID: {exp['annotation_id']}")
            print(f"Status: {exp['status']}")
            print(f"Criado em: {exp['created_at']}")
            print(f"Progresso: {exp.get('progress', 0):.1%}")
            print(f"Mensagem: {exp.get('message', 'N/A')}")
            print("-" * 70)
    else:
        print(f"Erro: {response.status_code}")
        print(response.text)

# =============================================================================
# EXAMPLE 5: AVAILABLE DATASETS
# =============================================================================

def exemplo_listar_datasets():
    """Lists available datasets"""
    print("\n" + "=" * 70)
    print("EXEMPLO 5: DATASETS DISPONÍVEIS")
    print("=" * 70)
    
    response = requests.get(f"{API_BASE_URL}/datasets")
    
    if response.status_code == 200:
        data = response.json()
        print("\nDatasets disponíveis:")
        for dataset in data['datasets']:
            print(f"  - {dataset}")
    else:
        print(f"Erro: {response.status_code}")
        print(response.text)

# =============================================================================
# EXAMPLE 6: PROMPT COMPARISON
# =============================================================================

def exemplo_comparacao_prompts():
    """Compares different prompt types"""
    print("\n" + "=" * 70)
    print("EXEMPLO 6: COMPARAÇÃO DE PROMPTS")
    print("=" * 70)
    
    prompt_types = ["base", "few_shot", "chain_of_thought", "simpler"]
    annotation_ids = []
    
    # Create annotations for each prompt type
    for prompt_type in prompt_types:
        config = {
            "dataset_name": "sst2",
            "models": ["gemma3-4b"],
            "prompt_type": prompt_type,
            "dataset_config": {
                "sample_size": 30,
                "random_state": 42
            },
            "results_dir": f"results/prompt_comparison/{prompt_type}"
        }
        
        print(f"\nCriando anotação com prompt: {prompt_type}")
        response = requests.post(f"{API_BASE_URL}/annotation", json=config)
        
        if response.status_code == 200:
            data = response.json()
            annotation_ids.append((prompt_type, data["annotation_id"]))
            print(f"  ✓ Anotação criada: {data['annotation_id']}")
        else:
            print(f"  ✗ Erro: {response.status_code}")
    
    # Wait for all annotations
    print("\n" + "=" * 70)
    print("AGUARDANDO CONCLUSÃO DAS ANOTAÇÕES...")
    print("=" * 70)
    
    results = {}
    for prompt_type, exp_id in annotation_ids:
        print(f"\nAguardando anotação {prompt_type}...")
        result = wait_for_anotacao(exp_id, check_interval=5)
        
        if result and result["status"] == "completed":
            results[prompt_type] = result.get("results", {})
    
    # Compare results
    print("\n" + "=" * 70)
    print("COMPARAÇÃO DE RESULTADOS")
    print("=" * 70)
    
    for prompt_type, result in results.items():
        print(f"\n{prompt_type.upper()}:")
        if "metrics" in result:
            metrics = result["metrics"][0] if result["metrics"] else {}
            print(f"  Accuracy: {metrics.get('accuracy', 'N/A')}")
            print(f"  F1 Score: {metrics.get('f1_score', 'N/A')}")

# =============================================================================
# MAIN
# =============================================================================

def main():
    """Runs all examples"""
    print("\n" + "=" * 70)
    print("API CLIENT - EXEMPLOS DE USO")
    print("=" * 70)
    
    # Health check
    print("\nVerificando saúde da API...")
    response = requests.get(f"{API_BASE_URL}/health")
    if response.status_code == 200:
        print("✓ API está online")
    else:
        print("✗ API não está respondendo")
        return
    
    # Menu
    while True:
        print("\n" + "=" * 70)
        print("ESCOLHA UM EXEMPLO:")
        print("=" * 70)
        print("1. Experimento Básico")
        print("2. Experimento Avançado")
        print("3. Prompt Customizado")
        print("4. Listar Anotações")
        print("5. Listar Datasets")
        print("6. Comparação de Prompts")
        print("0. Sair")
        print("=" * 70)
        
        choice = input("\nEscolha: ")
        
        if choice == "1":
            exemplo_basico()
        elif choice == "2":
            exemplo_avancado()
        elif choice == "3":
            exemplo_prompt_customizado()
        elif choice == "4":
            exemplo_listar_anotacoes()
        elif choice == "5":
            exemplo_listar_datasets()
        elif choice == "6":
            exemplo_comparacao_prompts()
        elif choice == "0":
            print("\nAté logo!")
            break
        else:
            print("\nOpção inválida!")
        
        input("\nPressione ENTER para continuar...")

if __name__ == "__main__":
    main()
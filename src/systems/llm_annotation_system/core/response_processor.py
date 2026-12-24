"""
Response Processor - Processes and extracts the LLMs' responses
"""

from typing import List
from loguru import logger
import re
import math

class ResponseProcessor:
    """
    Processes the LLMs' responses
    Responsibilities: extract categories, validate responses, normalize output
    """
    
    def __init__(self, categories: List[int]):
        """
        Args:
            categories: List of valid categories
        """
        self.categories = categories
        logger.debug(f"ResponseProcessor inicializado com {len(categories)} categorias")
    
    def extract_category(self, response: str, valid_categories: List[int] = None) -> int:
        """
        Extracts the category from the LLM response

        Args:
            response: Full LLM response
            valid_categories: Set of categories accepted for THIS text. If
                None (default), uses `self.categories` (all — baseline). In Phase 2,
                gets only the k candidates: an answer outside them becomes -1.

        Returns:
            Extracted category (int) or -1
        """
        valid = self.categories if valid_categories is None else valid_categories

        if response is None or response.strip() == "":
            logger.warning("Resposta é None ou ''")
            return -1
        
        response = response.strip()
        
        # Extract "CLASSIFICATION:" if present
        if "CLASSIFICATION:" in response:
            response = response.split("CLASSIFICATION:")[-1].strip()
        
        # First tries to convert directly
        try:
            value = int(response)
        except Exception:
            # If that fails, tries to extract the first number using regex
            match = re.search(r"-?\d+", response)
            if match:
                try:
                    value = int(match.group())
                except Exception:
                    logger.warning(f"Regex encontrou um número, mas falhou ao converter: {match.group()}")
                    return -1
            else:
                logger.warning(f"Falha ao converter resposta para inteiro e nenhum número encontrado: '{response[:50]}'")
                return -1
        
        # Check whether it is in the valid categories
        if value in valid:
            return value

        logger.warning(f"Categoria {value} não está na lista de válidas: {valid}")
        return -1

    def extract_label_and_confidence(self, response, valid_categories: List[int] = None):
        content = response.get("content", "")
        logprobs = response.get("logprobs")

        label = self.extract_category(content, valid_categories=valid_categories)
        label_token = str(label)

        confidence = None

        try:
            if logprobs:

                inside_think = False

                for token_info in logprobs:

                    token = token_info["token"].strip()

                    # detect reasoning
                    if token == "<think>":
                        inside_think = True
                        continue

                    if token == "</think>":
                        inside_think = False
                        continue

                    if inside_think:
                        continue

                    if token == label_token:
                        logprob = token_info["logprob"]
                        confidence = math.exp(logprob)
                        break

        except Exception:
            logger.warning("Logprob do label não disponível")

        return {
            "label": label,
            "confidence": confidence
        }
    
    def validate_response(self, response: str) -> bool:
        """
        Checks whether the response is valid
        
        Args:
            response: LLM response
            
        Returns:
            True if valid
        """
        category = self.extract_category(response)
        return category in self.categories

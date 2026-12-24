"""
Anonymizer - Generates the id_anonimo of each document
"""
from typing import Dict, Iterable

from loguru import logger

from src.systems.human_validation_system.sampling.seeded_hasher import SeededHasher


class AnonymousIdGenerator:
    """
    Generates stable anonymous ids per document.

    Responsibilities:
    - Derive the id only from (seed, text_id), without group,
      class or round information
    - Ensure uniqueness over the whole pool (hence, across all rounds)
    """

    def __init__(self, hasher: SeededHasher, prefix: str, length: int = 8):
        self.hasher = hasher
        self.prefix = prefix
        self.length = length
        logger.debug(f"AnonymousIdGenerator inicializado (prefixo='{prefix}')")

    def generate(self, text_ids: Iterable[str]) -> Dict[str, str]:
        """Map text_id -> id_anonimo; error on collision."""
        mapping = {
            str(t): f"{self.prefix}-{self.hasher.key('id_anonimo', t)[: self.length].upper()}"
            for t in text_ids
        }
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Colisão de id_anonimo; aumente `length`")
        return mapping

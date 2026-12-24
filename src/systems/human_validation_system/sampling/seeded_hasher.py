"""
Seeded Hasher - Reproducible pseudorandom order from seed and text_id
"""
import hashlib
from typing import Iterable

import pandas as pd


class SeededHasher:
    """
    Generates deterministic sort keys per document.

    The text_id identifies the document, but the order of the text_ids is the same for
    any seed. Sorting by sha256(seed|purpose|text_id) is equivalent to
    shuffling with that seed, without depending on the CSV row order or on
    the numpy/pandas version; the `purpose` separates independent draws
    (sampling, guide examples, spreadsheet order, anonymous id).
    """

    def __init__(self, seed: int, dataset_name: str):
        self.seed = seed
        self.dataset_name = dataset_name

    def key(self, purpose: str, text_id: str) -> str:
        """Hexadecimal key of a document for a purpose."""
        raw = f"{self.seed}|{self.dataset_name}|{purpose}|{text_id}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def keys(self, purpose: str, text_ids: Iterable[str]) -> pd.Series:
        """Keys of several documents, aligned with the input index if it is a Series."""
        index = text_ids.index if isinstance(text_ids, pd.Series) else None
        return pd.Series([self.key(purpose, str(t)) for t in text_ids], index=index)

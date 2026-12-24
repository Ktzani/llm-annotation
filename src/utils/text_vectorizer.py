"""
TF-IDF vectorization of the texts for instance selection.

Reproduces the bio-is framework preprocessing: stopword removal (scikit-learn
default list) and dropping of infrequent terms (``min_df``).
"""
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from loguru import logger

from src.config.instance_selection import TFIDF_CONFIG


class TextVectorizer:
    """``TfidfVectorizer`` wrapper with the framework default parameters."""

    def __init__(self, **tfidf_kwargs):
        self._params = {**TFIDF_CONFIG, **tfidf_kwargs}
        self.vectorizer = TfidfVectorizer(**self._params)

    def fit_transform(self, texts) -> csr_matrix:
        logger.info(f"Vetorizando {len(texts)} textos (TF-IDF: {self._params})")
        X = self.vectorizer.fit_transform(texts)
        logger.info(f"Matriz TF-IDF: {X.shape[0]} instâncias x {X.shape[1]} termos")
        return X.tocsr()

    def fit(self, texts) -> "TextVectorizer":
        """Learns the vocabulary/IDF only on the training texts (fit part)."""
        logger.info(f"Ajustando TF-IDF em {len(texts)} textos (fit): {self._params}")
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts) -> csr_matrix:
        """
        Vectorizes texts using the vocabulary already learned in ``fit`` — without
        relearning. Essential to avoid leakage when vectorizing the held-out set.
        """
        return self.vectorizer.transform(texts).tocsr()

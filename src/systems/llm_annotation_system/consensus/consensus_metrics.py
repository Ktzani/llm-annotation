"""
Consensus Metrics - Computation of agreement metrics
"""

import numpy as np
import pandas as pd
from typing import List
from collections import Counter
from scipy.stats import entropy
from sklearn.metrics import cohen_kappa_score
import itertools
from loguru import logger


class ConsensusMetrics:
    """
    Computes agreement metrics between annotators
    Responsibilities: statistical metrics, pairwise comparisons
    """
    
    def __init__(self, categories: List[str]):
        """
        Args:
            categories: List of possible categories
        """
        self.categories = categories
        logger.debug(f"ConsensusMetrics inicializado com {len(categories)} categorias")
    
    def calculate_pairwise_agreement(
        self,
        df: pd.DataFrame,
        annotator_cols: List[str]
    ) -> pd.DataFrame:
        """
        Computes pairwise agreement
        
        Args:
            df: DataFrame with annotations
            annotator_cols: Columns with annotations
            
        Returns:
            DataFrame with the agreement matrix
        """
        logger.debug("Calculando concordância par a par")
        
        n_annotators = len(annotator_cols)
        agreement_matrix = np.zeros((n_annotators, n_annotators))
        
        # Compute for each pair
        for i, j in itertools.combinations(range(n_annotators), 2):
            col_i = annotator_cols[i]
            col_j = annotator_cols[j]
            
            # Simple agreement
            agreement = (df[col_i] == df[col_j]).sum() / len(df)
            agreement_matrix[i, j] = agreement
            agreement_matrix[j, i] = agreement
        
        # Diagonal = 1 (agreement with itself)
        np.fill_diagonal(agreement_matrix, 1.0)
        
        return pd.DataFrame(
            agreement_matrix,
            index=annotator_cols,
            columns=annotator_cols
        )
    
    def calculate_cohen_kappa(
        self,
        df: pd.DataFrame,
        col1: str,
        col2: str
    ) -> float:
        """
        Computes Cohen's Kappa between two annotators
        
        Args:
            df: DataFrame
            col1: First column
            col2: Second column
            
        Returns:
            Cohen's Kappa
        """
        try:
            return cohen_kappa_score(df[col1], df[col2])
        except Exception as e:
            logger.warning(f"Erro ao calcular Cohen's Kappa: {e}")
            return 0.0
    
    def calculate_fleiss_kappa(
        self,
        df: pd.DataFrame,
        annotator_cols: List[str]
    ) -> float:
        """
        Computes Fleiss' Kappa for multiple annotators
        
        Args:
            df: DataFrame
            annotator_cols: Columns with annotations
            
        Returns:
            Fleiss' Kappa
        """
        logger.debug("Calculando Fleiss' Kappa")
        
        n = len(df)  # number of items
        k = len(annotator_cols)  # number of annotators
        
        # Frequency matrix
        matrix = np.zeros((n, len(self.categories)))
        
        for idx, row in df.iterrows():
            for col in annotator_cols:
                category = row[col]
                if category in self.categories:
                    cat_idx = self.categories.index(category)
                    matrix[idx, cat_idx] += 1
        
        # Observed agreement proportion
        P_i = (np.sum(matrix ** 2, axis=1) - k) / (k * (k - 1))
        P_bar = np.mean(P_i)
        
        # Proportion expected by chance
        p_j = np.sum(matrix, axis=0) / (n * k)
        P_e = np.sum(p_j ** 2)
        
        # Fleiss' Kappa
        if P_e == 1:
            return 1.0
        
        kappa = (P_bar - P_e) / (1 - P_e)
        return kappa
    
    def calculate_entropy(self, annotations: List[str]) -> float:
        """
        Computes the entropy of the annotations
        
        Args:
            annotations: List of annotations
            
        Returns:
            Entropy
        """
        counter = Counter(annotations)
        total = len(annotations)
        probs = [count / total for count in counter.values()]
        return entropy(probs, base=2)
    
    def interpret_kappa(self, kappa: float) -> str:
        """
        Interprets a Kappa value
        
        Args:
            kappa: Kappa value
            
        Returns:
            Textual interpretation
        """
        if kappa > 0.8:
            return "Excelente"
        elif kappa > 0.6:
            return "Bom"
        elif kappa > 0.4:
            return "Moderado"
        elif kappa > 0.2:
            return "Fraco"
        else:
            return "Muito Fraco"

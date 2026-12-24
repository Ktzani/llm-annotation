"""
Consensus Analyzer - Refactored consensus analysis
"""

import pandas as pd
from typing import List, Dict, Optional
from pathlib import Path
from loguru import logger

from src.systems.llm_annotation_system.consensus.consensus_metrics import ConsensusMetrics
from src.systems.llm_annotation_system.consensus.consensus_calculator import ConsensusCalculator

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

class ConsensusEvaluator:
    """
    Analyzes consensus between annotators
    
    Coordinates:
    - ConsensusMetrics: computation of statistical metrics
    - ConsensusCalculator: consensus computation and conflict resolution
    - Report generation
    - Identification of problematic cases
    """

    def __init__(
        self,
        calculator: ConsensusCalculator,
        categories: List[int],
        output_dir: Optional[str] = './results'
    ):
        """
        Args:
            categories: List of valid categories
            calculator: ConsensusCalculator instance (dependency injection)
        """
        self.calculator = calculator  # external component that computes the internal consensus
        self.categories = categories

        
        output_path = Path(output_dir)
        output_path = output_path.joinpath("consensus")
        output_path.mkdir(exist_ok=True, parents=True)
        self.output_path = output_path
        
        self.metrics = ConsensusMetrics(categories)

        logger.debug("ConsensusAnalyzer inicializado")

    # -------------------------------------------------------------------------
    # GLOBAL CONSENSUS (uses the ConsensusCalculator)
    # -------------------------------------------------------------------------

    def compute_consensus(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the ConsensusCalculator to the dataframe.

        Args:
            df: Original DataFrame with '*_consensus' columns

        Returns:
            DataFrame enriched with the columns:
            - all_annotations
            - consensus_score
            - resolved_annotation
            - needs_review
        """
        if self.calculator is None:
            raise RuntimeError(
                "ConsensusAnalyzer precisa receber um ConsensusCalculator para calcular consenso."
            )

        logger.info("Executando cálculo de consenso interno...")
        df = self.calculator.calculate_consensus(df)
        logger.success("Cálculo de consenso finalizado.")
        return df

    # -------------------------------------------------------------------------
    # FULL REPORT (ORCHESTRATOR)
    # -------------------------------------------------------------------------

    def generate_consensus_report(self, df: pd.DataFrame) -> Dict:
        logger.info("Gerando relatório completo de consenso...")

        annotator_cols = self.calculator._extract_consensus_columns(df)

        report = {
            "pairwise_agreement": self._report_pairwise_agreement(df, annotator_cols),
            "cohens_kappa": self._report_cohens_kappa(df, annotator_cols),
        }

        fleiss, interpretation = self._report_fleiss_kappa(df, annotator_cols)
        report["fleiss_kappa"] = fleiss
        report["fleiss_interpretation"] = interpretation

        problematic = self._report_problematic_cases(df, annotator_cols)
        report["problematic_cases"] = problematic

        logger.success("Relatório de consenso gerado com sucesso.")
        return report

    # -------------------------------------------------------------------------
    # 1. PAIRWISE AGREEMENT
    # -------------------------------------------------------------------------

    def _report_pairwise_agreement(self, df, annotator_cols):
        logger.debug("Calculando concordância par a par...")
        agreement_df = self.metrics.calculate_pairwise_agreement(df, annotator_cols)
        agreement_df.to_csv(self.output_path / "pairwise_agreement.csv", index=False)
        return agreement_df

    # -------------------------------------------------------------------------
    # 2. COHEN'S KAPPA
    # -------------------------------------------------------------------------

    def _report_cohens_kappa(self, df, annotator_cols):
        logger.debug("Calculando Cohen's Kappa...")

        kappa_results = []
        for i in range(len(annotator_cols)):
            for j in range(i + 1, len(annotator_cols)):
                kappa = self.metrics.calculate_cohen_kappa(
                    df, annotator_cols[i], annotator_cols[j]
                )
                kappa_results.append({
                    "annotator_1": annotator_cols[i],
                    "annotator_2": annotator_cols[j],
                    "cohens_kappa": kappa,
                    "interpretation": self.metrics.interpret_kappa(kappa)
                })

        kappa_df = pd.DataFrame(kappa_results)
        kappa_df.to_csv(self.output_path / "cohens_kappa.csv", index=False)
        return kappa_df

    # -------------------------------------------------------------------------
    # 3. FLEISS' KAPPA
    # -------------------------------------------------------------------------

    def _report_fleiss_kappa(self, df, annotator_cols):
        logger.debug("Calculando Fleiss' Kappa...")
        fleiss = self.metrics.calculate_fleiss_kappa(df, annotator_cols)
        interpretation = self.metrics.interpret_kappa(fleiss)

        logger.info(f"Fleiss' Kappa: {fleiss:.3f} ({interpretation})")
        return fleiss, interpretation

    # -------------------------------------------------------------------------
    # 4. PROBLEMATIC CASES
    # -------------------------------------------------------------------------

    def _report_problematic_cases(self, df, annotator_cols):
        logger.debug("Identificando casos problemáticos...")

        problematic = self.identify_problematic_cases(df, annotator_cols)

        if len(problematic) > 0:
            problematic.to_csv(self.output_path / "problematic_cases.csv", index=False)
            logger.info(f"Casos problemáticos: {len(problematic)}")

        return problematic
    
    def evaluate_ground_truth(
        self,
        df_with_consensus: pd.DataFrame,
        ground_truth_col: str = "ground_truth",
    ):
        """
        Evaluates the final consensus against the ground truth.
        
        Returns:
            - accuracy (float)
            - classification_report (str)
            - confusion_matrix (np.ndarray)
        """

        # Labels as integers: ground_truth may come as float from the CSV and would become key "0.0" in the report
        df_with_consensus = df_with_consensus.dropna(subset=[ground_truth_col, "resolved_annotation"]).copy()
        df_with_consensus[ground_truth_col] = df_with_consensus[ground_truth_col].astype(int)
        df_with_consensus["resolved_annotation"] = df_with_consensus["resolved_annotation"].astype(int)

        # ---------------------- ACCURACY ----------------------
        accuracy = accuracy_score(
            df_with_consensus[ground_truth_col],
            df_with_consensus["resolved_annotation"]
        )
        logger.success(f"\n🎯 Accuracy: {accuracy:.2%}")

        # ---------------------- REPORT ----------------------
        logger.info("\nClassification Report:")
        cls_report = classification_report(
            df_with_consensus[ground_truth_col],
            df_with_consensus["resolved_annotation"],
            output_dict=True
        )
        # sklearn returns support as float (e.g. 4682.0)
        for metrics in cls_report.values():
            if isinstance(metrics, dict) and "support" in metrics:
                metrics["support"] = int(metrics["support"])
        print(cls_report)

        # ---------------------- CONFUSION MATRIX ----------------------
        cm = confusion_matrix(
            df_with_consensus[ground_truth_col],
            df_with_consensus["resolved_annotation"],
            labels=self.categories
        )

        return accuracy, cls_report, cm

    # -------------------------------------------------------------------------
    # IDENTIFICATION OF PROBLEMATIC CASES
    # -------------------------------------------------------------------------

    def identify_problematic_cases(
        self,
        df: pd.DataFrame,
        annotator_cols: List[str],
        threshold: float = 0.6
    ) -> pd.DataFrame:
        """
        Identifies problematic cases — low consensus between annotators.

        Args:
            df: DataFrame
            annotator_cols: list of annotator columns
            threshold: minimum value to be considered reliable

        Returns:
            DataFrame with:
            - text_id
            - text
            - consensus_score
            - annotations
            - entropy
        """
        problematic = []

        for idx, row in df.iterrows():
            annotations = [row[col] for col in annotator_cols]

            from collections import Counter
            counter = Counter(annotations)

            most_common_count = counter.most_common(1)[0][1]
            consensus_score = most_common_count / len(annotations)

            if consensus_score < threshold:
                problematic.append({
                    'text_id': row.get('text_id', idx),
                    'text': row.get('text', '')[:100],
                    'consensus_score': consensus_score,
                    'annotations': dict(counter),
                    'entropy': self.metrics.calculate_entropy(annotations)
                })

        return pd.DataFrame(problematic)

"""
Guide Example Selector - Reserves the examples of the evaluator guide
"""
import pandas as pd
from loguru import logger

from src.systems.human_validation_system.sampling.seeded_hasher import SeededHasher


class GuideExampleSelector:
    """
    Chooses the guide examples before any round.

    Responsibilities:
    - Use only group C (the three LLMs and the reference coincide)
    - Prefer short texts: draws among those in the lower length quantile of the class
    - Return the examples so that they are removed from the sampling pool,
      which keeps them out of this and all future rounds
    """

    def __init__(
        self,
        hasher: SeededHasher,
        per_class: int,
        length_quantile: float,
        class_column: str = "ground_truth",
    ):
        self.hasher = hasher
        self.per_class = per_class
        self.length_quantile = length_quantile
        self.class_column = class_column
        logger.debug(f"GuideExampleSelector inicializado ({per_class} por classe)")

    def select(self, pool: pd.DataFrame) -> pd.DataFrame:
        """Examples per class (text_id, text, class), sorted by class."""
        group_c = pool[pool["grupo"] == "C"]
        picked = []

        for cls, docs in group_c.groupby(self.class_column):
            length = docs["text"].str.len()
            short = docs[length <= length.quantile(self.length_quantile)]
            ranked = short.assign(_rank=self.hasher.keys("exemplos_guia", short["text_id"]).values)
            chosen = ranked.sort_values("_rank").head(self.per_class)
            if len(chosen) < 2:
                logger.warning(f"Classe {cls}: apenas {len(chosen)} exemplo(s) disponível(is) no grupo C")
            picked.append(chosen)

        examples = pd.concat(picked).drop(columns="_rank")
        logger.info(f"Exemplos do guia reservados: {len(examples)}")
        return examples[["text_id", "text", self.class_column]].reset_index(drop=True)

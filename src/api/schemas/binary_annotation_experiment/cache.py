from pydantic import BaseModel, Field

class BinaryCacheConfig(BaseModel):
    """
    Binary annotation cache directory (no LLM response cache: intermediate.csv already stores everything).
    """

    dir: str = Field(
        default=r"C:\Users\gabri\Documents\GitHub\llm-annotation\data\.cache",
        description="Diretório de cache dos datasets baixados do HuggingFace Hub."
    )

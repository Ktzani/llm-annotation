"""
Evaluator schemas - what the evaluation screens may receive
"""
from typing import List, Optional

from pydantic import BaseModel

# None of these models has a reference label, LLM, group or class field:
# the response_model drops any extra field before it reaches the browser.

class ClassGuide(BaseModel):
    rotulo: str
    descricao: str
    exemplos: List[str]


class OptionsOut(BaseModel):
    classes: List[ClassGuide]
    opcao_indecidivel: str
    sim_nao: List[str]
    avisos: List[str] = []


class DatasetProgressOut(BaseModel):
    dataset: str
    rodada: Optional[int]
    rodada_aberta: bool
    respondidos: int
    total: int
    # For the round clock and the review window messages
    rodada_aberta_em: Optional[str] = None
    janela_revisao_minutos: int


class AnswerIn(BaseModel):
    rotulo_escolhido: str
    outro_rotulo_possivel: str
    qual_outro_rotulo: Optional[str] = None


class AnswerOut(BaseModel):
    id_anonimo: str
    posicao: int
    rotulo_escolhido: str
    outro_rotulo_possivel: str
    qual_outro_rotulo: Optional[str]
    atualizado_em: str


class DocumentOut(BaseModel):
    id_anonimo: str
    texto: str
    posicao: int
    total: int
    resposta: Optional[AnswerOut] = None


class NextDocumentOut(BaseModel):
    concluido: bool
    respondidos: int
    total: int
    documento: Optional[DocumentOut] = None
    # When everyone has finished: until when review is still possible (automatic closing)
    revisao_ate: Optional[str] = None
    # All three evaluators have answered everything (status only, never their answers)
    todos_terminaram: bool = False

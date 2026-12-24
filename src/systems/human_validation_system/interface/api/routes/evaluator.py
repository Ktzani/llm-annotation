"""
Evaluator routes: documents of the open round and the evaluator's own answers.

They only read the blind list (id_anonimo + text) and the evaluator's own answers;
they never access the answer key, group, class or the other evaluators' answers.
"""
from typing import List, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request

from src.systems.human_validation_system.interface.api.core.auth import require_evaluator
from src.systems.human_validation_system.interface.api.schemas.evaluator import (
    AnswerIn,
    AnswerOut,
    DatasetProgressOut,
    DocumentOut,
    NextDocumentOut,
    OptionsOut,
)
from src.systems.human_validation_system.interface.api.services.answer_validator import (
    AnswerValidator,
    InvalidAnswerError,
)
from src.systems.human_validation_system.output.evaluation_sheet_writer import EvaluationSheetWriter

router = APIRouter(prefix="/api/avaliacao", tags=["Avaliação"])


def _controller(request: Request):
    return request.app.state.controller


def _for_display(request: Request, doc: dict) -> dict:
    """Text as the evaluator sees it (without the duplicated books description); the data do not change."""
    return {**doc, "texto": _controller(request).text_cleaner.clean(doc["texto"])}


def _my_datasets(request: Request, user: str) -> List[str]:
    """Datasets the evaluator takes part in (each one evaluates only their own)."""
    settings = request.app.state.settings
    return [d for d in settings.experiments if user in settings.evaluators_for(d)]


def _check_access(request: Request, dataset: str, user: str) -> None:
    if dataset not in _my_datasets(request, user):
        raise HTTPException(status_code=404, detail="Dataset não encontrado")


def _open_round(request: Request, dataset: str, user: str) -> Tuple[str, int]:
    """Experiment key in the database and number of the open round."""
    _check_access(request, dataset, user)
    key = _controller(request).store_key(dataset)
    round_number = request.app.state.store.open_round(key)
    if round_number is None:
        raise HTTPException(status_code=409, detail="Não há rodada aberta para este dataset")
    return key, round_number


@router.get("/datasets", response_model=List[DatasetProgressOut])
def list_datasets(request: Request, user: str = Depends(require_evaluator)):
    store = request.app.state.store
    out = []
    for dataset in _my_datasets(request, user):
        key = _controller(request).store_key(dataset)
        current = store.current_round(key)
        is_open = bool(current and current["estado"] == "aberta")
        answered = total = 0
        if is_open:
            total = store.round_size(key, current["rodada"])
            answered = store.progress(key, current["rodada"], [user])[user]
        out.append(DatasetProgressOut(
            dataset=dataset,
            rodada=current["rodada"] if current else None,
            rodada_aberta=is_open,
            respondidos=answered,
            total=total,
            rodada_aberta_em=current["aberta_em"] if is_open else None,
            janela_revisao_minutos=request.app.state.settings.review_window_minutes,
        ))
    return out


@router.get("/{dataset}/opcoes", response_model=OptionsOut)
def options(dataset: str, request: Request, user: str = Depends(require_evaluator)):
    _check_access(request, dataset, user)
    try:
        guide = _controller(request).guide(dataset)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset não encontrado")
    return OptionsOut(**guide, sim_nao=EvaluationSheetWriter.YES_NO)


@router.get("/{dataset}/proximo", response_model=NextDocumentOut)
def next_document(dataset: str, request: Request, user: str = Depends(require_evaluator)):
    key, round_number = _open_round(request, dataset, user)
    store = request.app.state.store
    total = store.round_size(key, round_number)
    answered = store.progress(key, round_number, [user])[user]
    doc = store.next_unanswered(key, round_number, user)
    if doc is None:
        controller = _controller(request)
        deadline = controller.review_deadline(dataset)
        everyone_done = all(p["faltam"] == 0 for p in controller.progress(dataset, round_number).values())
        return NextDocumentOut(
            concluido=True, respondidos=answered, total=total,
            revisao_ate=deadline.isoformat(timespec="seconds") if deadline else None,
            todos_terminaram=everyone_done,
        )
    return NextDocumentOut(
        concluido=False, respondidos=answered, total=total, documento=DocumentOut(**_for_display(request, doc), total=total)
    )


@router.get("/{dataset}/respostas", response_model=List[AnswerOut])
def my_answers(dataset: str, request: Request, user: str = Depends(require_evaluator)):
    key, round_number = _open_round(request, dataset, user)
    return request.app.state.store.evaluator_responses(key, round_number, user)


@router.get("/{dataset}/documentos/{id_anonimo}", response_model=DocumentOut)
def get_document(dataset: str, id_anonimo: str, request: Request, user: str = Depends(require_evaluator)):
    key, round_number = _open_round(request, dataset, user)
    store = request.app.state.store
    doc = store.get_document(key, round_number, id_anonimo)
    if doc is None:
        raise HTTPException(status_code=404, detail="Documento não pertence à rodada aberta")
    answer = store.get_response(key, round_number, user, id_anonimo)
    return DocumentOut(
        **_for_display(request, doc),
        total=store.round_size(key, round_number),
        resposta=AnswerOut(id_anonimo=id_anonimo, posicao=doc["posicao"], **answer) if answer else None,
    )


@router.put("/{dataset}/respostas/{id_anonimo}", response_model=AnswerOut)
def save_answer(dataset: str, id_anonimo: str, body: AnswerIn, request: Request, user: str = Depends(require_evaluator)):
    key, round_number = _open_round(request, dataset, user)
    store = request.app.state.store
    doc = store.get_document(key, round_number, id_anonimo)
    if doc is None:
        raise HTTPException(status_code=404, detail="Documento não pertence à rodada aberta")

    controller = _controller(request)
    validator = AnswerValidator(controller.class_names(dataset), controller.guide(dataset)["opcao_indecidivel"])
    try:
        answer = validator.validate(**body.model_dump())
    except InvalidAnswerError as e:
        raise HTTPException(status_code=422, detail=str(e))

    store.save_response(key, round_number, user, id_anonimo, answer)
    saved = store.get_response(key, round_number, user, id_anonimo)
    return AnswerOut(id_anonimo=id_anonimo, posicao=doc["posicao"], **saved)

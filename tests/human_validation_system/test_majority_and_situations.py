"""
Majority among the three evaluators and classification into the five outcomes (with boundaries).
"""
import pandas as pd
import pytest

from src.systems.human_validation_system.estimation.human_label_aggregator import HumanLabelAggregator
from src.systems.human_validation_system.estimation.situation_classifier import SituationClassifier
from tests.human_validation_system.conftest import UNDECIDABLE

N = 3


def build(cases):
    """cases: (id, reference, LLM consolidated, [(chosen, other, which) x evaluators])."""
    key, responses = [], []
    for doc_id, ref, llm, answers in cases:
        key.append({"id_anonimo": doc_id, "grupo": "A", "classe_referencia": ref, "rotulo_referencia": 0,
                    "rotulo_consolidado": llm})
        for i, (chosen, other, which) in enumerate(answers, start=1):
            responses.append({"id_anonimo": doc_id, "avaliador": f"av{i}", "rotulo_escolhido": chosen,
                              "outro_rotulo_possivel": other, "qual_outro_rotulo": which})
    responses = pd.DataFrame(responses)
    docs = HumanLabelAggregator(N).aggregate(responses, pd.DataFrame(key))
    return SituationClassifier(N, UNDECIDABLE).classify(responses, docs).set_index("id_anonimo")


NO = ("não", None)


# ------------------------------------------------------------------ majority
@pytest.mark.parametrize("chosen, expected", [
    (["romance", "romance", "romance"], "romance"),
    (["romance", "romance", "history"], "romance"),
    (["romance", "history", "poetry"], None),
    ([UNDECIDABLE, UNDECIDABLE, "romance"], UNDECIDABLE),
    ([UNDECIDABLE, "romance", "history"], None),
])
def test_majority(chosen, expected):
    docs = build([("d", "history", "romance", [(c, *NO) for c in chosen])])
    value = docs.loc["d", "rotulo_humano"]
    assert (pd.isna(value) and expected is None) or value == expected


def test_incomplete_document_has_no_situation():
    docs = build([("d", "history", "romance", [("romance", *NO), ("romance", *NO)])])
    assert not docs.loc["d", "completo"]
    assert pd.isna(docs.loc["d", "situacao"])
    assert pd.isna(docs.loc["d", "acerto_referencia"])


def test_three_way_divergence_counts_as_not_confirmed():
    docs = build([("d", "history", "romance", [("romance", *NO), ("history", *NO), ("poetry", *NO)])])
    assert docs.loc["d", "acerto_referencia"] == 0
    assert docs.loc["d", "acerto_llm"] == 0


# ------------------------------------------------------------------ outcomes
@pytest.mark.parametrize("answers, expected", [
    # convergence to the reference / to another class
    ([("history", *NO)] * 3, "benchmark_correct"),
    ([("romance", *NO)] * 3, "benchmark_mislabeling"),
    ([("poetry", *NO), ("poetry", *NO), ("romance", *NO)], "benchmark_mislabeling"),
    # ambiguity boundary: support of the opposite side = 2 (ambiguous) vs 1 (not)
    ([("romance", "sim", "history"), ("romance", "sim", "history"), ("romance", *NO)], "genuine_ambiguity"),
    ([("romance", "sim", "history"), ("romance", *NO), ("romance", *NO)], "benchmark_mislabeling"),
    ([("romance", *NO), ("romance", "sim", "history"), ("history", *NO)], "genuine_ambiguity"),
    ([("romance", *NO), ("romance", *NO), ("history", *NO)], "benchmark_mislabeling"),
    ([("history", "sim", "romance"), ("history", *NO), ("romance", *NO)], "genuine_ambiguity"),
    # alternative outside the conflict does not create ambiguity
    ([("romance", "sim", "poetry"), ("romance", "sim", "poetry"), ("romance", *NO)], "benchmark_mislabeling"),
    # evaluators do not converge: lack of decision, not ambiguity
    ([("romance", *NO), ("history", *NO), ("poetry", *NO)], "unresolved_disagreement"),
    ([("romance", "sim", "history"), ("history", "sim", "romance"), ("poetry", *NO)], "unresolved_disagreement"),
    ([(UNDECIDABLE, *NO), ("romance", *NO), ("history", *NO)], "unresolved_disagreement"),
    # not possible to decide
    ([(UNDECIDABLE, *NO), (UNDECIDABLE, *NO), ("romance", *NO)], "insufficient_information"),
    ([(UNDECIDABLE, *NO), ("romance", *NO), ("romance", *NO)], "benchmark_mislabeling"),
])
def test_situations_conflict_group(answers, expected):
    docs = build([("d", "history", "romance", answers)])
    assert docs.loc["d", "situacao"] == expected


@pytest.mark.parametrize("answers, expected", [
    ([("poetry", *NO)] * 3, "benchmark_correct"),
    ([("poetry", "sim", "children"), ("poetry", "sim", "children"), ("poetry", *NO)], "genuine_ambiguity"),
    ([("poetry", "sim", "children"), ("poetry", "sim", "romance"), ("poetry", *NO)], "benchmark_correct"),
    ([("poetry", *NO), ("poetry", *NO), (UNDECIDABLE, *NO)], "benchmark_correct"),
])
def test_situations_control_group(answers, expected):
    """Group C: reference = LLM; ambiguity requires the SAME alternative with majority support."""
    docs = build([("d", "poetry", "poetry", answers)])
    assert docs.loc["d", "situacao"] == expected


def test_situation_indicators_are_exclusive():
    docs = build([
        ("a", "history", "romance", [("history", *NO)] * 3),
        ("b", "history", "romance", [("romance", *NO)] * 3),
        ("c", "history", "romance", [("romance", *NO), ("history", *NO), ("poetry", *NO)]),
        ("d", "history", "romance", [(UNDECIDABLE, *NO)] * 3),
        ("e", "history", "romance", [("romance", "sim", "history"), ("romance", "sim", "history"), ("romance", *NO)]),
    ])
    assert (docs[list(SituationClassifier.SITUATIONS)].sum(axis=1) == 1).all()
    assert set(docs["situacao"]) == set(SituationClassifier.SITUATIONS)


# ------------------------------------------------------------------ new class accepted
YA = "young adult"


@pytest.mark.parametrize("ref, llm, answers, situation, new_class", [
    # majority on the reference; young adult with support 2 is outside the conflict with romance
    ("history", "romance", [("history", "sim", YA), ("history", "sim", YA), ("history", *NO)], "benchmark_correct", YA),
    # majority on the LLM label; third class with support 2
    ("history", "romance", [("romance", "sim", "poetry"), ("romance", "sim", "poetry"), ("romance", *NO)],
     "benchmark_mislabeling", "poetry"),
    # support 1 is not enough
    ("history", "romance", [("history", "sim", YA), ("history", *NO), ("history", *NO)], "benchmark_correct", None),
    # the step 1 choice of the minority evaluator also counts as support
    ("history", "romance", [("history", "sim", "poetry"), ("history", *NO), ("poetry", *NO)], "benchmark_correct", "poetry"),
    # the competing label with support 2 is ambiguity, not a new class
    ("history", "romance", [("history", "sim", "romance"), ("history", "sim", "romance"), ("history", *NO)],
     "genuine_ambiguity", None),
    # group C: the most supported alternative becomes the competitor and cannot be the new class
    ("poetry", "poetry", [("poetry", "sim", "children"), ("poetry", "sim", "children"), ("poetry", *NO)],
     "genuine_ambiguity", None),
    # group C with two alternatives tied at 2: the _opposite tie-break picks romance; children is the new one
    ("poetry", "poetry", [("poetry", "sim", "children"), ("poetry", "sim", "romance"), ("children", "sim", "romance")],
     "genuine_ambiguity", "children"),
    # majority in a 3rd class: the LLM label with support 2 belongs to the conflict, not a new class
    ("history", "romance", [(YA, "sim", "romance"), (YA, *NO), ("romance", *NO)], "benchmark_mislabeling", None),
    # no majority choosing a label: always False
    ("history", "romance", [("romance", "sim", YA), ("history", "sim", YA), ("poetry", *NO)], "unresolved_disagreement", None),
    ("history", "romance", [(UNDECIDABLE, "sim", YA), (UNDECIDABLE, "sim", YA), ("romance", *NO)],
     "insufficient_information", None),
])
def test_new_class_accepted(ref, llm, answers, situation, new_class):
    doc = build([("d", ref, llm, answers)]).loc["d"]
    assert doc["situacao"] == situation  # the outcome does not change
    assert doc["new_class_accepted"] == (new_class is not None)
    assert (pd.isna(doc["new_class"]) and new_class is None) or doc["new_class"] == new_class


@pytest.mark.parametrize("ref, llm, answers, situation, expected", [
    # majority on young adult and reference with support 2: ambiguity with the benchmark, majority outside ref/LLMs
    ("history", "romance", [(YA, "sim", "history"), (YA, *NO), ("history", *NO)], "genuine_ambiguity", 1),
    ("history", "romance", [(YA, *NO)] * 3, "benchmark_mislabeling", 1),
    ("history", "romance", [("romance", *NO)] * 3, "benchmark_mislabeling", 0),
    ("history", "romance", [("history", *NO)] * 3, "benchmark_correct", 0),
    # no majority choosing a label counts 0 (same denominator as the outcomes)
    ("history", "romance", [("romance", *NO), ("history", *NO), (YA, *NO)], "unresolved_disagreement", 0),
    # group C (reference = LLMs): does not apply
    ("poetry", "poetry", [(YA, *NO)] * 3, "benchmark_mislabeling", None),
])
def test_third_class_majority(ref, llm, answers, situation, expected):
    doc = build([("d", ref, llm, answers)]).loc["d"]
    assert doc["situacao"] == situation
    assert (pd.isna(doc["third_class_majority"]) and expected is None) or doc["third_class_majority"] == expected


def test_extra_indicators_are_empty_for_incomplete_documents():
    docs = build([("d", "history", "romance", [(YA, "sim", "history"), (YA, "sim", "history")])])
    assert docs.loc[["d"], list(SituationClassifier.INDICATORS)].isna().all(axis=None)


# ------------------------------------------------------------------ support split (group B)
@pytest.mark.parametrize("answers, expected", [
    ([("history", *NO)] * 3, "support_reference_only"),
    ([("romance", *NO)] * 3, "support_llm_only"),
    ([("romance", "sim", "history"), ("romance", "sim", "history"), ("history", *NO)], "support_both"),
    ([(YA, *NO)] * 3, "support_neither"),
    # independent of the step 1 majority: no majority, but the reference has support 2
    ([("history", *NO), ("romance", "sim", "history"), (YA, *NO)], "support_reference_only"),
])
def test_support_split(answers, expected):
    doc = build([("d", "history", "romance", answers)]).loc["d"]
    flags = doc[list(SituationClassifier.SUPPORT_SPLIT)]
    assert flags.sum() == 1 and flags[expected] == 1


def test_support_split_only_for_conflict_and_complete_documents():
    docs = build([
        ("c", "poetry", "poetry", [("poetry", *NO)] * 3),
        ("i", "history", "romance", [("history", *NO)] * 2),
    ])
    assert docs[list(SituationClassifier.SUPPORT_SPLIT)].isna().all(axis=None)

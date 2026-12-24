"""
Round duration, per-dataset dashboard (never aggregated), notices to the evaluator and email on closing.
"""
import shutil

import pytest
from fastapi.testclient import TestClient

from src.config.human_validation import INCREMENT_SIZE, INITIAL_ROUND_SIZE, KAPPA_SPLIT_ROUND
from src.systems.human_validation_system.interface.api.core.settings import InterfaceSettings
from src.systems.human_validation_system.interface.api.server import create_app
from src.systems.human_validation_system.interface.api.services.email_notifier import EmailNotifier
from tests.human_validation_system.conftest import ADMIN_CODE, CODES, EVALUATORS_MAP, DATASET, DATE, answer_all, login

OTHER = "dblp"


class FakeNotifier:
    def __init__(self):
        self.sent = []

    def send(self, subject, body):
        self.sent.append((subject, body))


@pytest.fixture
def notifier(client):
    fake = FakeNotifier()
    client.app.state.controller.notifier = fake
    return fake


def state_of(client, admin, dataset):
    return next(s for s in client.get("/api/admin/status", headers=admin).json() if s["dataset"] == dataset)


def run_round(client, admin, evaluators, dataset=DATASET):
    if state_of(client, admin, dataset)["estado"] != "aberta":
        client.post(f"/api/admin/{dataset}/rodadas", headers=admin)
    for headers in evaluators.values():
        answer_all_for(client, headers, dataset)
    assert client.post(f"/api/admin/{dataset}/fechar", headers=admin).status_code == 200


def answer_all_for(client, headers, dataset):
    while True:
        nxt = client.get(f"/api/avaliacao/{dataset}/proximo", headers=headers).json()
        if nxt["concluido"]:
            return
        doc = nxt["documento"]["id_anonimo"]
        body = {"rotulo_escolhido": "children", "outro_rotulo_possivel": "não"}
        assert client.put(f"/api/avaliacao/{dataset}/respostas/{doc}", json=body, headers=headers).status_code == 200


# ------------------------------------------------------------------ duration
def test_round_duration_is_saved_when_closing(client, admin, evaluators, notifier):
    run_round(client, admin, evaluators)
    panel = client.get(f"/api/admin/{DATASET}/painel", headers=admin).json()
    closed = panel["rodadas"][0]
    assert closed["rodada"] == 1 and closed["documentos"] == 3 * INITIAL_ROUND_SIZE
    assert closed["concluida_em"] is not None and closed["fechada_em"] is not None
    assert closed["duracao_segundos"] >= 0


def test_open_round_exposes_start_time(client, admin, evaluators):
    client.post(f"/api/admin/{DATASET}/rodadas", headers=admin)
    status = client.get("/api/admin/status", headers=admin).json()[0]
    info = client.get("/api/avaliacao/datasets", headers=evaluators["avaliador_1"]).json()[0]
    assert status["aberta_em"] is not None
    assert info["rodada_aberta_em"] == status["aberta_em"]
    assert info["janela_revisao_minutos"] == 5


# ------------------------------------------------------------------ notices to the evaluator
def test_evaluator_knows_whether_others_finished(client, admin, evaluators):
    client.post(f"/api/admin/{DATASET}/rodadas", headers=admin)
    answer_all(client, evaluators["avaliador_1"])
    early = client.get(f"/api/avaliacao/{DATASET}/proximo", headers=evaluators["avaliador_1"]).json()
    assert early["concluido"] and not early["todos_terminaram"] and early["revisao_ate"] is None

    answer_all(client, evaluators["avaliador_2"])
    answer_all(client, evaluators["avaliador_3"])
    last = client.get(f"/api/avaliacao/{DATASET}/proximo", headers=evaluators["avaliador_3"]).json()
    assert last["todos_terminaram"] and last["revisao_ate"] is not None


# ------------------------------------------------------------------ dashboard
def test_dashboard_metrics_are_always_cumulative(client, admin, evaluators, notifier):
    """As in the sequential procedure: each round shows the cumulative value up to it, never the round alone."""
    run_round(client, admin, evaluators)
    run_round(client, admin, evaluators)
    metrics = client.get(f"/api/admin/{DATASET}/painel", headers=admin).json()["metricas"]

    def n(round_number, group="A"):
        return next(m["n"] for m in metrics if m["rodada"] == round_number
                    and m["grupo"] == group and m["metrica"] == "acerto_referencia")

    assert "escopo" not in metrics[0]
    assert n(1) == INITIAL_ROUND_SIZE and n(2) == INITIAL_ROUND_SIZE + INCREMENT_SIZE  # cumulative
    path = client.app.state.controller.validation_dir(DATASET) / "estimativas" / "metricas_por_rodada.csv"
    assert path.exists()


def test_dashboard_is_per_dataset_and_rounds_are_independent(results_dir, tmp_path):
    shutil.copytree(results_dir / DATASET, results_dir / OTHER)
    settings = InterfaceSettings({DATASET: DATE, OTHER: DATE}, str(results_dir), CODES, ADMIN_CODE, evaluators_by_dataset=EVALUATORS_MAP)
    client = TestClient(create_app(settings))
    client.app.state.controller.notifier = FakeNotifier()
    admin = login(client, "admin", ADMIN_CODE)
    evaluators = {u: login(client, u, c) for u, c in CODES.items()}

    client.post(f"/api/admin/{OTHER}/rodadas", headers=admin)
    run_round(client, admin, evaluators, DATASET)

    status = {s["dataset"]: s for s in client.get("/api/admin/status", headers=admin).json()}
    assert (status[DATASET]["rodada"], status[DATASET]["estado"]) == (2, "aberta")  # books is already in round 2
    assert (status[OTHER]["rodada"], status[OTHER]["estado"]) == (1, "aberta")      # dblp is still in round 1
    assert client.get(f"/api/admin/{OTHER}/painel", headers=admin).json() == {"dataset": OTHER, "rodadas": [], "metricas": []}
    assert client.get(f"/api/admin/{DATASET}/painel", headers=admin).json()["rodadas"][0]["rodada"] == 1


def test_reset_also_clears_dashboard(client, admin, evaluators, notifier):
    run_round(client, admin, evaluators)
    client.post("/api/admin/reiniciar", json={"confirmacao": "REINICIAR"}, headers=admin)
    assert client.get(f"/api/admin/{DATASET}/painel", headers=admin).json()["metricas"] == []


# ------------------------------------------------------------------ email
def test_email_sent_when_round_closes_with_next_round_info(client, admin, evaluators, notifier):
    run_round(client, admin, evaluators)
    assert len(notifier.sent) == 1
    subject, body = notifier.sent[0]
    assert DATASET in subject and "rodada 1" in subject
    assert "rodada 2 já foi aberta" in body and "Duração" in body


def test_email_says_when_next_round_was_not_opened(client, admin, evaluators, notifier):
    client.put("/api/admin/automacao", json={"proxima_automatica": False}, headers=admin)
    run_round(client, admin, evaluators)
    assert "não foi aberta automaticamente" in notifier.sent[0][1]


def test_email_notifier_is_disabled_without_credentials():
    notifier = EmailNotifier("alguem@exemplo.com", "smtp.gmail.com", 587, None, None)
    assert not notifier.enabled
    notifier.send("assunto", "corpo")  # neither sends nor raises an error


def test_email_notifier_prefers_resend_when_key_exists(monkeypatch):
    notifier = EmailNotifier("admin@exemplo.com", "smtp.gmail.com", 587, None, None, resend_api_key="re_123")
    assert notifier.enabled and notifier.channel == "resend"

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout):
        captured["request"] = request
        return FakeResponse()

    monkeypatch.setattr(
        "src.systems.human_validation_system.interface.api.services.email_notifier.urllib.request.urlopen", fake_urlopen
    )
    notifier._deliver("assunto", "corpo")
    request = captured["request"]
    assert request.get_header("Authorization") == "Bearer re_123"
    assert b'"to": ["admin@exemplo.com"]' in request.data


def test_smtp_settings_from_env(monkeypatch):
    monkeypatch.setenv("HV_NOTIFY_EMAIL", "admin@exemplo.com")
    monkeypatch.setenv("HV_SMTP_USER", "remetente@gmail.com")
    monkeypatch.setenv("HV_SMTP_PASSWORD", "abcd efgh ijkl mnop")
    from src.config.human_validation import EVALUATORS
    for user in EVALUATORS:
        monkeypatch.setenv(InterfaceSettings.code_variable(user), "x")
    monkeypatch.setenv("HV_ADMIN_CODE", ADMIN_CODE)
    settings = InterfaceSettings.from_env({DATASET: DATE}, "data/results")
    assert settings.smtp_password == "abcdefghijklmnop"
    assert settings.notify_email == "admin@exemplo.com"
    assert settings.resend_api_key is None

    monkeypatch.setenv("HV_RESEND_API_KEY", "re_123")
    assert InterfaceSettings.from_env({DATASET: DATE}, "data/results").resend_api_key == "re_123"


def test_experiments_come_from_one_variable_per_dataset(monkeypatch):
    monkeypatch.setenv("HV_EXPERIMENT_BOOKS", "2026-09-13_07-19-54")
    monkeypatch.delenv("HV_EXPERIMENT_DBLP", raising=False)
    monkeypatch.setenv("HV_EXPERIMENT_AGNEWS", "ignorado")  # outside VALIDATION_DATASETS
    assert InterfaceSettings.experiments_from_env() == {"books": "2026-09-13_07-19-54"}

    monkeypatch.setenv("HV_EXPERIMENT_DBLP", "2026-09-13_18-46-30")
    assert InterfaceSettings.experiments_from_env() == {"books": "2026-09-13_07-19-54", "dblp": "2026-09-13_18-46-30"}


def test_old_summary_without_new_outcome_still_renders(client, admin, evaluators, notifier):
    """Summary saved before unresolved_disagreement existed: the status does not break, it only omits the metric."""
    import pandas as pd

    from src.systems.human_validation_system.estimation.stopping_status import StoppingStatusReader

    run_round(client, admin, evaluators)
    path = StoppingStatusReader.summary_path(client.app.state.controller.validation_dir(DATASET), 1)
    summary = pd.read_csv(path)
    summary[summary["metrica"] != "unresolved_disagreement"].to_csv(path, index=False)

    result = state_of(client, admin, DATASET)["resultado"]
    assert "unresolved_disagreement" not in result["grupos"]["A"]["metricas"]
    assert "acerto_referencia" in result["grupos"]["A"]["metricas"]


def test_closing_a_round_recomputes_previous_rounds(client, admin, evaluators, notifier):
    """Metric created after round 1: when round 2 closes, round 1 is recomputed and shows up in the dashboard."""
    controller = client.app.state.controller
    run_round(client, admin, evaluators)
    key = controller.store_key(DATASET)
    old = controller.store.round_metrics(key)
    controller.store.save_round_metrics(key, 1, controller.SCOPE, old[old["metrica"] != "unresolved_disagreement"])

    run_round(client, admin, evaluators)
    metrics = client.get(f"/api/admin/{DATASET}/painel", headers=admin).json()["metricas"]
    rounds = {m["rodada"] for m in metrics if m["metrica"] == "unresolved_disagreement"}
    assert rounds == {1, 2}
    n1 = {m["grupo"]: m["n"] for m in metrics if m["rodada"] == 1 and m["metrica"] == "acerto_referencia"}
    assert n1 == {"A": INITIAL_ROUND_SIZE, "B": INITIAL_ROUND_SIZE, "C": INITIAL_ROUND_SIZE}  # round 1 with its own docs only


def test_recompute_without_closing_adds_new_metrics(client, admin, evaluators, notifier):
    """Recomputing redoes the closed rounds with the current metrics without closing or opening a round."""
    controller = client.app.state.controller
    run_round(client, admin, evaluators)
    key = controller.store_key(DATASET)
    old = controller.store.round_metrics(key)
    controller.store.save_round_metrics(key, 1, controller.SCOPE, old[old["metrica"] != "new_class_accepted"])
    before = state_of(client, admin, DATASET)

    response = client.post(f"/api/admin/{DATASET}/recalcular", headers=admin)
    assert response.status_code == 200
    after = state_of(client, admin, DATASET)
    assert (after["rodada"], after["estado"]) == (before["rodada"], before["estado"])
    metrics = client.get(f"/api/admin/{DATASET}/painel", headers=admin).json()["metricas"]
    assert {m["rodada"] for m in metrics if m["metrica"] == "new_class_accepted"} == {1}
    grupos = after["resultado"]["grupos"]
    assert "new_class_accepted" in grupos["A"]["metricas"]
    assert "third_class_majority" in grupos["A"]["metricas"]
    assert "third_class_majority" not in grupos["C"]["metricas"]  # dashboard shows "—" in the control group


def test_recompute_requires_a_closed_round(client, admin):
    assert client.post(f"/api/admin/{DATASET}/recalcular", headers=admin).status_code == 409


def test_result_has_group_b_support_split_and_kappa_by_block(client, admin, evaluators, notifier):
    run_round(client, admin, evaluators)
    result = state_of(client, admin, DATASET)["resultado"]
    b, c = result["grupos"]["B"], result["grupos"]["C"]
    split = ("support_reference_only", "support_llm_only", "support_both", "support_neither")
    assert sum(b["metricas"][m]["theta"] for m in split) == pytest.approx(1.0)
    assert not any(m in c["metricas"] for m in split)  # reference = LLMs in the control group
    assert result["kappa_corte"] == KAPPA_SPLIT_ROUND
    assert b["n_kappa_inicio"] == INITIAL_ROUND_SIZE and b["n_kappa_fim"] == 0 and b["kappa_fleiss_fim"] is None

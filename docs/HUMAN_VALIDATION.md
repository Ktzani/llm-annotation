# Human validation

Three readers per dataset audit a sample of LLM votes against the benchmark label, in rounds, without ever seeing the benchmark label or the model votes. The system draws the sample, serves it through a small web app, consolidates the answers, estimates class-weighted proportions with confidence intervals and decides after each round whether a group needs more documents.

Code: `src/systems/human_validation_system/`. Settings: `src/config/human_validation.py`. Entry point: `src/run_human_validation.py`.

The paper audits Books and DBLP. Its results use rounds 1–7 for Books and rounds 1–10 for DBLP.

## Contents

- [Protocol](#protocol)
- [Running the web interface](#running-the-web-interface)
- [Deployment](#deployment)
- [Outputs](#outputs)
- [Spreadsheet workflow (legacy)](#spreadsheet-workflow-legacy)
- [Paired support analysis](#paired-support-analysis)
- [Tests](#tests)

## Protocol

### Sampling frame

The input is the consensus file of an annotation run, `<results>/<dataset>/<date>/consensus/dataset_consenso.csv`. It must have three `<model>_consensus` columns, `ground_truth`, `resolved_annotation`, `text_id` and `text`. Documents with any invalid vote (`-1`) are dropped. The remaining documents fall into three groups (`sampling/agreement_grouper.py`):

| Group | Votes | Meaning |
|---|---|---|
| A | unanimous, all three differ from the benchmark label | the models agree on another label |
| B | split, only the dissenter matches the benchmark label | the majority missed the benchmark label |
| C | unanimous, all three match the benchmark label | control |

Other patterns (all distinct, split with the majority on the benchmark label, split with nobody on it) are outside the frame.

Before any draw, the guide examples are removed from the pool: for each class, 3 short texts from group C (at or below the 25% length quantile), chosen by a seeded hash (`sampling/guide_example_selector.py`). This gives 24 examples for Books and 30 for DBLP.

### Rounds

- A stratum is a (group, benchmark class) pair. Each stratum has a fixed queue ordered by `sha256("<seed>|<dataset>|amostragem|<text_id>")`, so the draw does not depend on row order or library versions (`sampling/seeded_hasher.py`).
- Round 1 draws 30 documents per group, allocated proportionally to class size with at least 2 per class (`sampling/proportional_allocator.py`).
- Later rounds draw 30 documents split equally among the groups that have not stopped: 10, 15 or 30 per group.
- Sampling is without replacement: each round takes the next documents from each queue (`sampling/incremental_sampler.py`).
- Documents are shuffled across groups within a round, and all three readers see the same order.
- Every round is recorded in an append-only ledger, `amostragem.json` (`sampling/sampling_ledger.py`). The ledger stores the seed, the source CSV's sha256, the stratum sizes `N_h` and each round's allocation and documents. It refuses to continue if the seed or the source file changes, and every new round replays the earlier ones to check them.

### Judgments

Each reader answers each document in two stages:

1. Choose the best label from the class list, or the option "it is not possible to decide with this text".
2. Say whether another label could reasonably be justified and, if yes, which one.

Readers can revise their answers until the round closes. Documents carry only an anonymous ID (`BK-XXXXXXXX`, `DB-XXXXXXXX`).

### Outcomes

A label has **support** when at least two distinct readers chose it in either stage. A **reader majority** means at least two matching first choices. The **comparison label** is the models' majority label in groups A and B. In group C it is the most-supported class other than the majority choice and the "cannot decide" option (ties go to the larger class code).

The rules below apply in order, and the first match decides (`estimation/situation_classifier.py`):

| # | Code name | Paper name | Rule |
|---|---|---|---|
| 1 | `insufficient_information` | Insufficient information | the majority chose "cannot decide" |
| 2 | `unresolved_disagreement` | Unresolved disagreement | three different first choices |
| 3 | `genuine_ambiguity` | Ambiguity | a majority exists and the opposite label has support |
| 4 | `benchmark_correct` | Benchmark label endorsed | the majority chose the benchmark label |
| 5 | `benchmark_mislabeling` | Benchmark label rejected | the majority chose another class |

The opposite label is the comparison label when the majority chose the benchmark label, and the benchmark label otherwise.

Extra indicators that do not change the outcome:
- `new_class_accepted`: a class outside the benchmark, model, majority and comparison labels has support.
- `third_class_majority`: in groups A and B, the majority chose neither the benchmark label nor the models' label.
- The support split for documents where the benchmark and model labels differ: `support_reference_only`, `support_llm_only`, `support_both` and `support_neither`.

### Estimation and stopping

Strata are benchmark classes within a group (`estimation/stratified_estimator.py`). With `N_h` the stratum size and `n_h` the cumulative sample:

- θ̂ = Σ w_h x_h / n_h, with w_h = N_h / Σ N_j over strata with at least one sampled document.
- Variance uses a pseudo-count k = 0.25: p̃_h = (x_h + k) / (n_h + 2k) and V̂ = Σ w_h² p̃_h(1 − p̃_h) / n_h. The correction affects only the variance.
- Margin of error: 1.96 √V̂. The interval is clipped to [0, 1].

The stopping statistic counts in `x_h` the documents where at least two readers chose the benchmark label first. `n_h` also includes documents with no majority. After each complete round, a group stops when n ≥ 30 and the margin of error is at most 0.05 (`estimation/pipeline.py`). Each outcome in the table above is estimated the same way, with its own count in place of `x_h`.

The pseudo-count was chosen by simulating the sequential procedure (`poetry run python -m scripts.simulate_pseudo_count`).

Fleiss' κ is computed on first choices of complete documents, overall and split into rounds 1–4 and 5 onward (`estimation/inter_rater_agreement.py`).

### Settings

All in `src/config/human_validation.py`:

| Setting | Value | Meaning |
|---|---|---|
| `HUMAN_VALIDATION_SEED` | 42 | seed for every hash |
| `INITIAL_ROUND_SIZE` | 30 | documents per group in round 1 |
| `INCREMENT_SIZE` | 10 | documents per group in later rounds, before redistribution |
| `REDISTRIBUTE_STOPPED_QUOTA` | `True` | stopped groups' slots go to active groups |
| `MIN_PER_CLASS_FIRST_ROUND` | 2 | minimum per class in round 1 |
| `MIN_SAMPLE_FOR_STOPPING` | 30 | no stop below this sample size |
| `MOE_THRESHOLD` | 0.05 | margin of error to stop |
| `CONFIDENCE_LEVEL` | 0.95 | interval level |
| `VARIANCE_PSEUDO_COUNT` | 0.25 | k in the variance |
| `KAPPA_SPLIT_ROUND` | 5 | κ is also reported before and from this round |
| `EXAMPLES_PER_CLASS` | 3 | guide examples per class |
| `EVALUATORS_BY_DATASET` | 3 anonymous logins per dataset | `books_1`…`books_3`, `dblp_1`…`dblp_3` |
| `REVIEW_WINDOW_MINUTES` | 5 | review time after the last reader finishes; 0 disables auto-close |
| `AUTO_START_NEXT_ROUND` | `True` | open the next round automatically |
| `INTERFACE_PORT` | 8001 | web app port |

`CLASS_DEFINITIONS` and `GUIDE_NOTES` hold the class descriptions and notices shown to readers.

## Running the web interface

The app is FastAPI plus plain HTML/JS. Its screens are in Portuguese.

- **Readers** (`/avaliar`) log in with their login and code. They see only the open round of their own dataset, answer in the two stages and can revise until the round closes. Each answer is saved immediately.
- **Administrator** (`/admin`) uploads the consensus file, opens rounds, follows each reader's progress, sees the per-round dashboard and downloads the consolidated workbook.

Reader routes never return the benchmark label, model votes, group or class.

### Environment

Create a `.env` in the repository root (never commit it):

```env
HV_ADMIN_CODE=<code>
HV_EVALUATOR_BOOKS_1_CODE=<code>
HV_EVALUATOR_BOOKS_2_CODE=<code>
HV_EVALUATOR_BOOKS_3_CODE=<code>
HV_EVALUATOR_DBLP_1_CODE=<code>
HV_EVALUATOR_DBLP_2_CODE=<code>
HV_EVALUATOR_DBLP_3_CODE=<code>

# Optional: reader names, shown only on the administrator screen
# HV_EVALUATOR_BOOKS_1_NAME=<name>

# Docker or server only (locally they come from run_human_validation.py)
HV_EXPERIMENT_BOOKS=<annotation-run-date>
HV_EXPERIMENT_DBLP=<annotation-run-date>
HV_RESULTS_DIR=/app/data/results
```

| Variable | Default | Meaning |
|---|---|---|
| `HV_EXPERIMENT_<DATASET>` | none | annotation run (date folder) used for that dataset |
| `HV_RESULTS_DIR` | `data/results` | root of the annotation results |
| `HV_ADMIN_CODE` | required | administrator code |
| `HV_EVALUATOR_<LOGIN>_CODE` | required | one code per reader login |
| `HV_EVALUATOR_<LOGIN>_NAME` | the login | reader name, shown only on the administrator screen; names are kept out of the repository |
| `HV_DB_PATH` | `<parent of results>/validacao_humana/validacao_humana.db` | SQLite file |
| `HV_INCREMENT_SIZE` | 10 | per-group increment |
| `HV_NOTIFY_EMAIL` | none | who receives the round-closed email |
| `HV_RESEND_API_KEY`, `HV_RESEND_FROM` | none | email via Resend (HTTPS) |
| `HV_SMTP_USER`, `HV_SMTP_PASSWORD`, `HV_SMTP_HOST`, `HV_SMTP_PORT` | Gmail host, 587 | email via SMTP |

The app checks the codes at startup and names any missing variable.

### Local run

In `src/run_human_validation.py`, set `mode = "interface"` and the annotation run dates in `experiments`, then run from the repository root:

```bash
poetry run python -m src.run_human_validation
```

The app starts at `http://localhost:8001`.

### Round lifecycle

1. Run the consensus of the annotation run (`src/run_consensus.py`) once, before round 1. Do not run it again afterwards: the ledger checks the file's sha256.
2. In `/admin`, upload `dataset_consenso.csv` for each dataset and click **Iniciar primeira rodada** (start first round).
3. Readers answer in `/avaliar`.
4. When the last reader finishes, everyone has `REVIEW_WINDOW_MINUTES` to revise; any edit restarts the window. A background check closes the round within about 30 s after the window ends. The administrator can also click **Fechar rodada** (close round).
5. Closing a round:
   - refuses if any reader has pending documents;
   - locks the answers;
   - re-estimates every round so far with the current rules;
   - stores the cumulative metrics;
   - rewrites the consolidated workbook;
   - opens the next round for the groups that have not stopped, if automation is on;
   - sends the email.

Other admin actions:
- **Recalcular métricas** (recompute) re-estimates closed rounds with the current rules.
- The automation toggles turn auto-open and auto-close on or off.
- Reset moves a dataset's data to `validacao_humana/_backup/<dataset>_<date>_<timestamp>/` before clearing it.

Each annotation run date has its own rounds, so test runs never mix with final ones.

### Email notification

On close, the app emails the round duration, the primary metric per group and whether the next round was opened. With `HV_RESEND_API_KEY` set it uses Resend over HTTPS; this is required on hosts that block SMTP, such as Railway's Hobby plan. Otherwise it uses SMTP with STARTTLS. Without credentials, the notice only goes to the log. A failed email never blocks the close.

### Routes

| Method | Path | Caller |
|---|---|---|
| GET | `/`, `/avaliar`, `/admin` | public (pages redirect without a session) |
| GET | `/api/saude`, `/api/versao` | public (health, asset version) |
| POST | `/api/login` | public |
| GET | `/api/usuarios` | public (reader logins for the login screen) |
| GET | `/api/avaliacao/datasets` | reader |
| GET | `/api/avaliacao/{dataset}/opcoes` | reader (classes, descriptions, examples) |
| GET | `/api/avaliacao/{dataset}/proximo` | reader (next unanswered document) |
| GET | `/api/avaliacao/{dataset}/respostas` | reader (own answers) |
| GET | `/api/avaliacao/{dataset}/documentos/{id_anonimo}` | reader |
| PUT | `/api/avaliacao/{dataset}/respostas/{id_anonimo}` | reader (save or revise an answer) |
| GET | `/api/admin/status` | admin |
| POST | `/api/admin/{dataset}/rodadas` | admin (open next round) |
| POST | `/api/admin/{dataset}/fechar` | admin (close round) |
| POST | `/api/admin/{dataset}/recalcular` | admin (recompute) |
| GET, PUT | `/api/admin/automacao` | admin (automation toggles) |
| PUT | `/api/admin/{dataset}/consenso` | admin (upload consensus CSV) |
| GET | `/api/admin/{dataset}/painel` | admin (dashboard) |
| GET | `/api/admin/{dataset}/planilha` | admin (workbook download) |
| POST | `/api/admin/reiniciar`, `/api/admin/{dataset}/reiniciar` | admin (reset, with confirmation) |

Authentication uses a bearer token issued at login.

## Deployment

The app keeps state in SQLite and runs the auto-close in-process, so it must run as **a single instance**.

### Railway

`railway.toml` builds `docker/Dockerfile.validacao`, a slim image with only the validation dependencies, and checks health on `/api/saude`.

1. Create a project from the repository and select the branch.
2. Add a volume mounted at `/app/data`. It holds the consensus files, the database, the rounds and the workbooks.
3. Set the variables from [Environment](#environment), with `HV_RESULTS_DIR=/app/data/results` and `HV_RESEND_API_KEY` for email.
4. Generate a public domain.
5. In `/admin`, upload each dataset's consensus file and start round 1. Send each reader the address and only their own code.

### Virtual machine

1. Clone the repository and create the `.env`.
2. Copy `data/results/<dataset>/<date>/consensus/dataset_consenso.csv` for each dataset. If rounds already exist, also copy `data/validacao_humana/`, which includes the database.
3. Start: `docker compose -f docker/docker-compose.validacao.yml up -d --build`. The port is `HV_PORT`, default 8001.
4. For HTTPS without a domain, a tunnel such as `cloudflared tunnel --url http://localhost:8001` gives a temporary public address.

### Backups

Everything lives in `data/validacao_humana/`, next to `data/results/`. Copy it regularly, preferably with the server stopped or with `sqlite3 validacao_humana.db ".backup copy.db"`. Download the consolidated workbook from `/admin` after each round.

## Outputs

```
data/validacao_humana/
  validacao_humana.db                     # SQLite: rounds, documents, answers, sessions, settings, metrics
  _backup/                                # data moved here by resets
  <dataset>/<date>/
    amostragem.json                       # sampling ledger
    exemplos_guia.csv, guia_avaliador.md  # guide examples and reader guide
    rodada_XX/documentos_rodada.csv       # documents of round XX
    rodada_XX/gabarito.csv                # answer key (benchmark label, model votes, group)
    estimativas/                          # estimates (see below)
    validacao_consolidada_<dataset>.xlsx  # consolidated workbook
```

The database never stores the answer key, and the answers hold only the anonymous logins.

`estimativas/`:
- `estimativa_ate_rodada_XX.csv`: one row per group and metric, with n, θ̂, variance, margin of error, interval, κ, agreement and stopping status.
- `estratos_ate_rodada_XX.csv`: `N_h`, `n_h`, θ̂_h, variance and weight per stratum.
- `documentos_ate_rodada_XX.csv`: per-document human label, outcome and support.
- `historico.csv`: one row per round.
- `metricas_por_rodada.csv`: cumulative metrics per round.

Consolidated workbook sheets:
- `respostas_individuais`: every answer.
- `consolidado_documentos`: per-document consolidation, with the answer key.
- `resumo`: estimates up to the last round.
- `historico`: one row per round.

## Spreadsheet workflow (legacy)

Before the web app, rounds ran with spreadsheets. `src/run_human_validation.py` still has two modes for this:

- `mode = "rodada"` draws the next round (or regenerates round `round_number`). It writes the round files and one `planilha_avaliacao_<login>.xlsx` per reader.
- `mode = "estimativa"` reads the filled spreadsheets and writes `estimativas/`.

Do not run `estimativa` on rounds collected through the web app: those rounds have no spreadsheets, so every document would count as pending and the estimates would be overwritten. For web data, use **Recalcular métricas** in `/admin`.

## Paired support analysis

`analysis/paired_support.py` measures, in group B, how often readers support the dissenter's label m versus the majority label M. It reports stratified proportions for m only, M only, both and neither, plus the paired difference between support for m and support for M, overall and by period (rounds 1–4 versus 5 onward). It reads the consolidated workbook and the ledger, and is used by `src/notebooks/mq/validacao_apoio_pareado.ipynb`.

## Tests

```bash
poetry run pytest tests/human_validation_system
```

The tests use a synthetic consensus file and cover:
- the round lifecycle, including that incomplete rounds never close and that answers lock on close;
- the majority rule and the five outcomes, with boundary cases;
- that no reader route, page or table exposes labels, votes or groups;
- consensus upload and locking, the review window, automation, reset, the workbook, the dashboard and the email.

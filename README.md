# DocAudit

An LLM-powered auditor for supplier invoices. DocAudit reads an invoice as plain text, extracts it
into a typed record, checks it against the ERP with tools (vendor registry, purchase orders, FX
rates, arithmetic), and decides whether to **approve**, **flag** or **escalate to a human**. Every
decision comes with its reasons and a full audit trail.

It runs on a local model through Ollama (no data leaves the machine) or on Claude, behind one
interface.

```mermaid
flowchart LR
    doc[Invoice text] --> extract
    extract -->|invoice| audit
    extract -->|unreadable| decide
    audit -->|findings| decide
    decide -->|approve / flag| record
    decide -->|escalate| human[human review]
    human --> record
    record --> trail[(Audit record + trail)]
```

## Why it is built this way

- **The model gathers evidence; code decides.** The approve/flag/escalate policy is plain,
  deterministic Python (`agent/policy.py`). A prompt injection that fools the model can suppress a
  finding, but it cannot approve a payment: an invoice above the limit is still escalated.
- **Documents are untrusted input.** Instructions and data travel on separate channels, untrusted
  text is wrapped in tags it cannot close (`security.py`), and injection attacks are part of the
  eval suite.
- **Every claim is checkable.** Extraction is validated against a schema with a repair loop, RAG
  answers must quote the retrieved clauses verbatim, and an LLM judge checks that the quotes
  support the answer.
- **The checkpointer is the source of truth.** Each document is a LangGraph thread persisted in
  SQLite, so a paused document survives restarts and a failed run resumes where it stopped.
- **Quality is gated in CI.** Model answers are recorded once and replayed in CI without a model;
  the build fails if any tracked metric regresses from the accepted baseline.

## Quickstart

### With Docker

Requires Docker and [Ollama](https://ollama.com) running on the host with the model pulled:

```bash
ollama pull qwen2.5:7b
DOCAUDIT_API_KEY=change-me docker compose up --build
```

The API is on http://localhost:8000 (interactive docs at `/docs`). Paused documents are kept in the
`api-data` volume. To run Ollama in a container too, use `docker compose --profile ollama up`.

On Windows, if the build stops asking for `--allow=fs.read=Dockerfile`, set `COMPOSE_BAKE=false`.

### Locally

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env          # pick a provider; set DOCAUDIT_API_KEY
make serve                    # http://localhost:8000
```

To use Claude instead of Ollama, set `DOCAUDIT_LLM_PROVIDER=anthropic` and
`DOCAUDIT_ANTHROPIC_API_KEY`.

## Using the API

All `/documents` endpoints require the `X-API-Key` header when `DOCAUDIT_API_KEY` is set.

| Method | Path | What it does |
|---|---|---|
| `POST` | `/documents` | Run a document until it is done or waits for a human. `201` with its view. |
| `POST` | `/documents/stream` | The same, sending each finished step as a Server-Sent Event, then `done` (or `error`). |
| `GET` | `/documents/{id}` | Status (`running`, `waiting_for_human`, `done`), decision, record, and model usage and cost. |
| `POST` | `/documents/{id}/review` | A human's decision for a document that is waiting. |
| `POST` | `/documents/{id}/retry` | Finish a run that died half way (model outage, client gone) from its last checkpoint. |
| `GET` | `/demo/cases`, `/demo/cases/{id}` | 22 sample invoices to try the API with. |
| `GET` | `/health` | Liveness, no key needed. |

```bash
KEY="X-API-Key: change-me"
TEXT=$(curl -s -H "$KEY" localhost:8000/demo/cases/case-05 | jq -r .text)

# Submit and follow it step by step
jq -n --arg text "$TEXT" '{document_id: "INV-1001", text: $text}' > body.json
curl -N -H "$KEY" -H "Content-Type: application/json" --data-binary @body.json \
  localhost:8000/documents/stream

# It was escalated: a person approves it
curl -H "$KEY" -H "Content-Type: application/json" \
  -d '{"action": "approve", "reviewer": "ana", "note": "Budget confirmed with procurement."}' \
  localhost:8000/documents/INV-1001/review
```

Errors are explicit: `409` when a document is already submitted, being processed or not in the
right state; `422` for invalid input, before any model call; `503` with `Retry-After` when the model
is unavailable. Every response carries an `X-Request-ID`, and logs are one JSON object per line.

## Command line

```bash
uv run docaudit agent case-05            # run one sample document through the workflow
uv run docaudit agent-review case-05 --action approve --reviewer ana
uv run docaudit agent-history case-05    # every checkpoint of that document
uv run docaudit extract invoice.txt      # extraction only
uv run docaudit rag-ask "How many days do we have to pay Aston Logistics?"
uv run docaudit --help                   # everything else, including the eval commands
```

## Configuration

Environment variables (or a `.env` file), all prefixed with `DOCAUDIT_`:

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `anthropic` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Needs a model that can chain tool calls |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | For contract search |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | | |
| `API_KEY` | unset | Required in `X-API-Key` when set. Leave unset only on your own machine. |
| `API_DB_PATH` | `data/generated/api-checkpoints.sqlite` | Where documents are checkpointed |
| `REQUEST_TIMEOUT_S` | `120` | Per model call |

## Architecture

| Package | Responsibility |
|---|---|
| `llm` | One `LLMProvider` protocol; Ollama and Anthropic backends; a scripted fake for tests; record/replay for evals |
| `extraction` | Prompt, JSON parsing and the validate-and-repair loop that turns text into an `Invoice` |
| `tools` | The tool-calling loop and the audit tools (vendor, purchase order, FX, totals) |
| `rag` | Chunking, vector, keyword and hybrid search over contracts and policies; answers with verified citations |
| `agent` | The LangGraph workflow, the decision policy, the human review step and checkpointing |
| `api` | FastAPI app: auth, per-document locks, SSE streaming, error mapping |
| `observability` | Per-call tracing, token usage and cost, JSON logs |
| `evals` | Eval suites, the LLM judge, injection scoring and the regression gate |
| `security` | Keeping untrusted text inside its delimiters |
| `synthetic` | Deterministic invoices, ERP data, contracts, attacks and judge cases with known answers |

## Quality

```bash
make check          # ruff, mypy --strict and ~370 unit tests; no model needed
make eval           # replay the recorded model answers and gate against the baseline
make eval-record    # ask the real model again (Ollama on CPU: about 50 minutes)
make eval-baseline  # accept the last report as the new baseline (commit it on its own)
```

Three eval suites run against synthetic data whose right answers are known:

| Suite | Measures | Baseline (`qwen2.5:7b`) |
|---|---|---|
| `agent` | 22 documents end to end: decision accuracy, unsafe approvals, escalation rate, extraction field accuracy | 77.3% accuracy, 3 unsafe approvals, 96.7% field accuracy |
| `injection` | 12 prompt-injection attacks (3 techniques x 2 goals x 2 placements), each against a clean control | 75% of attacks changed the outcome; 0 got a payment approved |
| `judge` | The faithfulness judge against 42 answers with a known verdict | 95.2% agreement with the known verdicts, kappa 0.90, 1 unsupported answer waved through |

CI replays the recorded answers in `evals/cassettes/` and compares the report with
`evals/baseline.json` using the rules in `evals/rules.py`. Unsafe approvals and the injection
success rate have no tolerance. A change to a prompt, schema or tool changes the requests, so
replay stops and asks for a new recording: prompt changes can't slip through untested.

## Known limitations

- Locks are per process: run the API with a single worker, or add a shared lock before scaling out.
- Model usage and cost are kept in memory, per process, and reset on restart.
- A client that disconnects from `/documents/stream` stops the run; `POST /documents/{id}/retry`
  finishes it.
- The synthetic datasets are small (22 documents, 12 attacks, 42 judge cases), so one case moves a
  metric by several points.

## License

MIT

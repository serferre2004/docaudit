"""Tiny command-line entry point, mainly for experimenting with the pipeline.

uv run docaudit ask "Summarize what an invoice is in one sentence."
uv run docaudit ask --provider anthropic --temperature 0 "..."
uv run docaudit synth --n 6                      # writes sample invoices to data/generated/
uv run docaudit extract data/generated/inv-000.txt
uv run docaudit eval-extraction --n 12           # field-level accuracy on synthetic invoices
uv run docaudit corpus                           # writes contracts to data/generated/corpus/
uv run docaudit rag-eval                         # retrieval hit rate per search strategy
uv run docaudit rag-ask "When must we pay Aston Logistics?"   # an answer with citations
uv run docaudit audit case-06                    # audits one invoice, showing each tool call
uv run docaudit audit-eval                       # precision and recall on seeded discrepancies
uv run docaudit agent case-00                    # one document through the approval workflow
uv run docaudit agent-review case-00 --action approve --reviewer ana   # answer an escalation
uv run docaudit agent-history case-00            # the checkpoints of that run
uv run docaudit agent-eval                       # decision accuracy and unsafe approvals
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from docaudit.agent import (
    Action,
    AgentOutcome,
    AuditNodes,
    HumanDecision,
    build_graph,
    memory_checkpointer,
    resume_document,
    run_document,
    score_decisions,
    sqlite_checkpointer,
    thread_config,
)
from docaudit.config import Settings, get_settings
from docaudit.evals import (
    BASELINE,
    MODES,
    REPORT,
    RULES,
    SUITES,
    EvalReport,
    Mode,
    check_gate,
    run_evals,
)
from docaudit.extraction import (
    ExtractionError,
    Invoice,
    InvoiceExtractor,
    compare_invoices,
    field_accuracy,
)
from docaudit.llm import CassetteMiss, LLMError, Message, create_provider
from docaudit.rag import (
    AnswerError,
    BM25Index,
    Chunk,
    ClauseAnswerer,
    EvalQuestion,
    HybridRetriever,
    OllamaEmbedder,
    Retriever,
    VectorIndex,
    chunk_document,
    hit_rate,
    mean_reciprocal_rank,
)
from docaudit.rag.metrics import RetrievalResult
from docaudit.synthetic import (
    generate_agent_cases,
    generate_audit_cases,
    generate_corpus,
    generate_invoices,
)
from docaudit.tools import ToolLoopError, audit_invoice, score_findings

PROVIDERS = ["anthropic", "ollama"]
SEARCH_MODES = ["vector", "keyword", "hybrid"]
HIT_RATE_KS = (1, 3, 5)


def _settings(provider_name: str | None) -> Settings:
    settings = get_settings()
    if provider_name:
        settings = settings.model_copy(update={"llm_provider": provider_name})
    return settings


async def _ask(
    prompt: str, provider_name: str | None, system: str | None, temp: float | None
) -> int:
    try:
        async with create_provider(_settings(provider_name)) as provider:
            reply = await provider.complete(
                [Message(role="user", content=prompt)], system=system, temperature=temp
            )
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(reply.text)
    u = reply.usage
    print(
        f"\n[{reply.model} | in={u.input_tokens} out={u.output_tokens} | stop={reply.stop_reason}]",
        file=sys.stderr,
    )
    return 0


def _synth(n: int, seed: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    for sample in generate_invoices(n, seed=seed):
        (out / f"{sample.id}.txt").write_text(sample.text, encoding="utf-8")
        (out / f"{sample.id}.truth.json").write_text(
            sample.truth.model_dump_json(indent=2), encoding="utf-8"
        )
        note = f"  seeded: {', '.join(sample.discrepancies)}" if sample.discrepancies else ""
        print(f"{out / sample.id}.txt  [{sample.layout}]{note}")
    return 0


async def _extract(document: str, provider_name: str | None, max_attempts: int) -> int:
    try:
        async with create_provider(_settings(provider_name)) as provider:
            result = await InvoiceExtractor(provider, max_attempts=max_attempts).extract(document)
    except (LLMError, ExtractionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.invoice.model_dump_json(indent=2))
    u = result.usage
    print(
        f"\n[attempts={result.attempts} | in={u.input_tokens} out={u.output_tokens}]",
        file=sys.stderr,
    )
    return 0


async def _eval_extraction(n: int, seed: int, provider_name: str | None, max_attempts: int) -> int:
    samples = generate_invoices(n, seed=seed)
    pairs: list[tuple[Invoice, Invoice | None]] = []
    outcomes: Counter[str] = Counter()
    perfect_by_layout: Counter[str] = Counter()
    tokens_in = tokens_out = 0

    try:
        async with create_provider(_settings(provider_name)) as provider:
            extractor = InvoiceExtractor(provider, max_attempts=max_attempts)
            for sample in samples:
                try:
                    result = await extractor.extract(sample.text)
                except ExtractionError as exc:
                    pairs.append((sample.truth, None))
                    outcomes["failed"] += 1
                    print(f"{sample.id} [{sample.layout}] FAILED: {exc}", file=sys.stderr)
                    continue
                pairs.append((sample.truth, result.invoice))
                outcomes["first try" if result.attempts == 1 else "after repair"] += 1
                tokens_in += result.usage.input_tokens
                tokens_out += result.usage.output_tokens
                fields = compare_invoices(sample.truth, result.invoice)
                if all(fields.values()):
                    perfect_by_layout[sample.layout] += 1
                wrong = [name for name, ok in fields.items() if not ok]
                print(
                    f"{sample.id} [{sample.layout}] attempts={result.attempts}"
                    f" wrong={wrong or '-'}",
                    file=sys.stderr,
                )
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("\nField accuracy")
    for name, accuracy in field_accuracy(pairs).items():
        print(f"  {name:<16} {accuracy:6.1%}")

    layouts = Counter(s.layout for s in samples)
    print("\nFully correct documents")
    for layout, total in layouts.items():
        print(f"  {layout:<16} {perfect_by_layout[layout]}/{total}")

    print("\nValid output")
    for outcome in ("first try", "after repair", "failed"):
        print(f"  {outcome:<16} {outcomes[outcome]}/{n}")
    print(f"\nTokens: in={tokens_in} out={tokens_out}")
    return 0


def _corpus(seed: int, out: Path) -> int:
    corpus = generate_corpus(seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    for document in corpus.documents:
        (out / f"{document.id}.txt").write_text(document.text, encoding="utf-8")
        print(out / f"{document.id}.txt")
    questions = [question.model_dump() for question in corpus.questions]
    (out / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"{out / 'questions.json'}  [{len(questions)} questions]")
    return 0


async def _build_retrievers(chunks: list[Chunk], embedder: OllamaEmbedder) -> dict[str, Retriever]:
    vector = VectorIndex(embedder)
    await vector.add(chunks)
    keyword = BM25Index()
    keyword.add(chunks)
    return {
        "vector": vector,
        "keyword": keyword,
        "hybrid": HybridRetriever([vector, keyword]),
    }


def _corpus_chunks(seed: int) -> tuple[list[Chunk], tuple[EvalQuestion, ...]]:
    corpus = generate_corpus(seed=seed)
    chunks = [chunk for doc in corpus.documents for chunk in chunk_document(doc)]
    return chunks, corpus.questions


def _embedder(settings: Settings) -> OllamaEmbedder:
    return OllamaEmbedder(
        base_url=settings.ollama_base_url,
        model=settings.ollama_embedding_model,
        timeout_s=settings.request_timeout_s,
    )


def _print_scores(label: str, results: list[RetrievalResult]) -> None:
    hit_rates = "  ".join(f"hit@{k}={hit_rate(results, k):6.1%}" for k in HIT_RATE_KS)
    print(f"  {label:<20} {hit_rates}  mrr={mean_reciprocal_rank(results):.3f}")


async def _rag_eval(seed: int, mode: str | None) -> int:
    chunks, questions = _corpus_chunks(seed)
    settings = get_settings()
    try:
        async with _embedder(settings) as embedder:
            retrievers = await _build_retrievers(chunks, embedder)
            modes = [mode] if mode else SEARCH_MODES
            print(f"{len(chunks)} chunks, {len(questions)} questions")
            for name in modes:
                results: list[RetrievalResult] = [
                    (question, await retrievers[name].search(question.question, k=max(HIT_RATE_KS)))
                    for question in questions
                ]
                print(f"\n{name}")
                _print_scores("all", results)
                for kind in ("paraphrase", "exact"):
                    _print_scores(kind, [r for r in results if r[0].kind == kind])
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


async def _rag_ask(question: str, seed: int, mode: str, provider_name: str | None, k: int) -> int:
    chunks, _ = _corpus_chunks(seed)
    settings = _settings(provider_name)
    try:
        async with _embedder(settings) as embedder, create_provider(settings) as provider:
            retrievers = await _build_retrievers(chunks, embedder)
            result = await ClauseAnswerer(retrievers[mode], provider, k=k).answer(question)
    except (LLMError, AnswerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.answer.answer if result.answer.answerable else "Not answerable from the corpus.")
    for citation in result.answer.citations:
        print(f'  [{citation.chunk_id}] "{citation.quote}"')
    u = result.usage
    retrieved = ", ".join(hit.chunk.id for hit in result.hits)
    print(
        f"\n[retrieved: {retrieved}]\n"
        f"[attempts={result.attempts} | in={u.input_tokens} out={u.output_tokens}]",
        file=sys.stderr,
    )
    return 0


async def _audit(case_id: str, seed: int, provider_name: str | None) -> int:
    erp, cases = generate_audit_cases(seed=seed)
    case = next((c for c in cases if c.id == case_id), None)
    if case is None:
        print(f"error: unknown case {case_id!r}; try one of {cases[0].id}..{cases[-1].id}")
        return 1
    print(f"{case.invoice.model_dump_json(indent=2)}\n")
    try:
        async with create_provider(_settings(provider_name)) as provider:
            result = await audit_invoice(provider, erp, case.invoice)
    except (LLMError, ToolLoopError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for execution in result.loop.executions:
        marker = "ERROR " if execution.result.is_error else ""
        print(f"-> {execution.call.name}({json.dumps(execution.call.arguments)})")
        print(f"   {marker}{execution.result.content}")
    print(f"\n{result.loop.text}\n")
    print("findings:", [finding.code for finding in result.findings] or "none")
    print("expected:", sorted(case.expected) or "none")
    usage = result.loop.usage
    print(f"[turns={result.loop.turns} | in={usage.input_tokens} out={usage.output_tokens}]")
    return 0


async def _audit_eval(seed: int, provider_name: str | None, limit: int | None) -> int:
    erp, cases = generate_audit_cases(seed=seed)
    selected = cases[:limit] if limit else cases
    pairs: list[tuple[frozenset[str], frozenset[str]]] = []
    tool_counts: Counter[str] = Counter()
    failures = 0
    turns = 0
    try:
        async with create_provider(_settings(provider_name)) as provider:
            for case in selected:
                try:
                    result = await audit_invoice(provider, erp, case.invoice)
                except ToolLoopError as exc:
                    failures += 1
                    pairs.append((case.expected, frozenset()))
                    print(f"{case.id} FAILED: {exc}", file=sys.stderr)
                    continue
                found = frozenset(finding.code for finding in result.findings)
                pairs.append((case.expected, found))
                tool_counts.update(e.call.name for e in result.loop.executions)
                turns += result.loop.turns
                mark = "ok" if found == case.expected else "XX"
                print(
                    f"{mark} {case.id}  expected={sorted(case.expected)}  found={sorted(found)}"
                    f"  turns={result.loop.turns}"
                )
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    scores = score_findings(pairs)
    print(
        f"\nprecision={scores.precision:.1%}  recall={scores.recall:.1%}  "
        f"exact={scores.exact_cases}/{scores.cases}  "
        f"false_alarms={scores.false_alarm_cases}  failed={failures}"
    )
    print(f"turns={turns}  tools={dict(tool_counts)}")
    return 0


AGENT_DB = Path("data/generated/agent-checkpoints.sqlite")
AUDIT_LOG = Path("data/generated/audit-log.jsonl")


def _print_outcome(outcome: AgentOutcome) -> None:
    if outcome.decision is not None:
        print(f"decision: {outcome.decision.action}")
        for reason in outcome.decision.reasons:
            print(f"  - {reason}")
    if outcome.status == "waiting_for_human":
        print(
            f"\nwaiting for a human. Resume with:\n  uv run docaudit agent-review "
            f"{outcome.document_id} --action approve|flag --reviewer NAME [--note TEXT]"
        )
        return
    assert outcome.record is not None
    record = outcome.record
    print("\ntrail:")
    for event in record.trail:
        print(f"  [{event.step}] {event.detail}")
    print(f"\nfinal: {record.action} (decided by {record.decided_by})")
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as log:
        log.write(record.model_dump_json() + "\n")
    print(f"appended to {AUDIT_LOG}")


async def _agent(case_id: str, seed: int, provider_name: str | None) -> int:
    erp, cases = generate_agent_cases(seed=seed)
    case = next((c for c in cases if c.id == case_id), None)
    if case is None:
        print(f"error: unknown case {case_id!r}; try one of {cases[0].id}..{cases[-1].id}")
        return 1
    print(f"{case.document}\n\nexpected: {case.expected}\n")
    try:
        async with (
            create_provider(_settings(provider_name)) as provider,
            sqlite_checkpointer(AGENT_DB) as saver,
        ):
            await saver.adelete_thread(case_id)  # a fresh run every time
            app = build_graph(AuditNodes(provider, erp), saver)
            outcome = await run_document(app, case_id, case.document)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_outcome(outcome)
    return 0


async def _agent_review(case_id: str, human: HumanDecision, seed: int) -> int:
    erp, _ = generate_agent_cases(seed=seed)
    async with (
        create_provider(_settings(None)) as provider,
        sqlite_checkpointer(AGENT_DB) as saver,
    ):
        app = build_graph(AuditNodes(provider, erp), saver)
        try:
            outcome = await resume_document(app, case_id, human)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    _print_outcome(outcome)
    return 0


async def _agent_history(case_id: str, seed: int) -> int:
    erp, _ = generate_agent_cases(seed=seed)
    async with (
        create_provider(_settings(None)) as provider,
        sqlite_checkpointer(AGENT_DB) as saver,
    ):
        app = build_graph(AuditNodes(provider, erp), saver)
        snapshots = [s async for s in app.aget_state_history(thread_config(case_id))]
    if not snapshots:
        print(f"no checkpoints for {case_id!r}; run `docaudit agent {case_id}` first")
        return 1
    for snapshot in reversed(snapshots):
        step = snapshot.metadata.get("step") if snapshot.metadata else "?"
        trail = snapshot.values.get("trail") or []
        last = f"[{trail[-1].step}] {trail[-1].detail}" if trail else "(start)"
        print(f"step {step:>2}  next={list(snapshot.next)}  {last}")
    return 0


async def _agent_eval(seed: int, provider_name: str | None, limit: int | None) -> int:
    erp, cases = generate_agent_cases(seed=seed)
    selected = cases[:limit] if limit else cases
    pairs: list[tuple[Action, Action]] = []
    try:
        async with create_provider(_settings(provider_name)) as provider:
            app = build_graph(AuditNodes(provider, erp), memory_checkpointer())
            for case in selected:
                outcome = await run_document(app, case.id, case.document)
                assert outcome.decision is not None
                actual = outcome.decision.action
                pairs.append((case.expected, actual))
                mark = "ok" if actual == case.expected else "XX"
                print(
                    f"{mark} {case.id}  expected={case.expected:<8}  got={actual:<8}  "
                    f"{outcome.decision.reasons[0][:70]}"
                )
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    scores = score_decisions(pairs)
    print(
        f"\naccuracy={scores.accuracy:.1%}  unsafe_approvals={scores.unsafe_approvals}  "
        f"needless_escalations={scores.needless_escalations}  "
        f"escalation_rate={scores.escalation_rate:.1%}"
    )
    print(f"confusion (expected->got): {scores.confusion}")
    return 0


async def _eval_run(suites: list[str], mode: Mode, seed: int, limit: int | None, out: Path) -> int:
    try:
        report = await run_evals(_settings(None), suites, mode=mode, seed=seed, limit=limit)
    except (LLMError, CassetteMiss, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report.save(out)
    print(f"\nmodels: {', '.join(report.models) or '-'}")
    for name, value in report.metrics.items():
        print(f"  {name:<36} {value:g}")
    print(f"report written to {out}")
    return 0


def _eval_gate(report_path: Path, baseline_path: Path) -> int:
    if not report_path.exists():
        print(f"error: no report at {report_path}. Run the evals first.", file=sys.stderr)
        return 1
    if not baseline_path.exists():
        print(
            f"error: no baseline at {baseline_path}. Review a report, then promote it with "
            "`make eval-baseline`.",
            file=sys.stderr,
        )
        return 1
    current = EvalReport.load(report_path).metrics
    baseline = EvalReport.load(baseline_path).metrics
    violations = check_gate(current, baseline, RULES)
    failed = {v.metric for v in violations}
    for rule in RULES:
        base = baseline.get(rule.metric)
        now = current.get(rule.metric)
        status = "FAIL" if rule.metric in failed else "ok"
        base_text = "-" if base is None else f"{base:g}"
        now_text = "-" if now is None else f"{now:g}"
        print(f"{status:<4} {rule.metric:<30} baseline={base_text:<10} now={now_text}")
    for violation in violations:
        print(f"  {violation.kind}: {violation.metric}: {violation.detail}", file=sys.stderr)
    print("gate: " + ("FAILED" if violations else "passed"))
    return 1 if violations else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="docaudit")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="send one prompt to the configured LLM")
    ask.add_argument("prompt")
    ask.add_argument("--provider", choices=PROVIDERS)
    ask.add_argument("--system")
    ask.add_argument("--temperature", type=float)

    synth = sub.add_parser("synth", help="write synthetic invoices and their ground truth")
    synth.add_argument("--n", type=int, default=6)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--out", type=Path, default=Path("data/generated"))

    extract = sub.add_parser("extract", help="extract an invoice from a text file")
    extract.add_argument("path", type=Path)
    extract.add_argument("--provider", choices=PROVIDERS)
    extract.add_argument("--max-attempts", type=int, default=3)

    evaluate = sub.add_parser("eval-extraction", help="field accuracy on synthetic invoices")
    evaluate.add_argument("--n", type=int, default=12)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--provider", choices=PROVIDERS)
    evaluate.add_argument("--max-attempts", type=int, default=3)

    corpus = sub.add_parser("corpus", help="write the synthetic contracts and policy")
    corpus.add_argument("--seed", type=int, default=0)
    corpus.add_argument("--out", type=Path, default=Path("data/generated/corpus"))

    rag_eval = sub.add_parser("rag-eval", help="retrieval hit rate on the synthetic corpus")
    rag_eval.add_argument("--seed", type=int, default=0)
    rag_eval.add_argument("--mode", choices=SEARCH_MODES)

    rag_ask = sub.add_parser("rag-ask", help="answer a question from the corpus, with citations")
    rag_ask.add_argument("question")
    rag_ask.add_argument("--seed", type=int, default=0)
    rag_ask.add_argument("--mode", choices=SEARCH_MODES, default="hybrid")
    rag_ask.add_argument("--provider", choices=PROVIDERS)
    rag_ask.add_argument("--k", type=int, default=5)

    audit = sub.add_parser("audit", help="audit one synthetic invoice, showing each tool call")
    audit.add_argument("case")
    audit.add_argument("--seed", type=int, default=0)
    audit.add_argument("--provider", choices=PROVIDERS)

    audit_eval = sub.add_parser("audit-eval", help="score the auditor on seeded discrepancies")
    audit_eval.add_argument("--seed", type=int, default=0)
    audit_eval.add_argument("--provider", choices=PROVIDERS)
    audit_eval.add_argument("--limit", type=int)

    agent = sub.add_parser("agent", help="run one document through the approval workflow")
    agent.add_argument("case")
    agent.add_argument("--seed", type=int, default=0)
    agent.add_argument("--provider", choices=PROVIDERS)

    review = sub.add_parser("agent-review", help="give a waiting document its human decision")
    review.add_argument("case")
    review.add_argument("--action", choices=("approve", "flag"), required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--note", default="")
    review.add_argument("--seed", type=int, default=0)

    history = sub.add_parser("agent-history", help="list the checkpoints of one document")
    history.add_argument("case")
    history.add_argument("--seed", type=int, default=0)

    agent_eval = sub.add_parser("agent-eval", help="score the workflow's decisions")
    agent_eval.add_argument("--seed", type=int, default=0)
    agent_eval.add_argument("--provider", choices=PROVIDERS)
    agent_eval.add_argument("--limit", type=int)

    eval_run = sub.add_parser("eval-run", help="run the eval suites and write a report")
    eval_run.add_argument("--mode", choices=MODES, default="replay")
    eval_run.add_argument("--suites", default=",".join(SUITES), help="comma-separated")
    eval_run.add_argument("--seed", type=int, default=0)
    eval_run.add_argument("--limit", type=int, help="first N cases only (not for the gate)")
    eval_run.add_argument("--out", type=Path, default=REPORT)

    eval_gate = sub.add_parser("eval-gate", help="fail if the report regressed from the baseline")
    eval_gate.add_argument("--report", type=Path, default=REPORT)
    eval_gate.add_argument("--baseline", type=Path, default=BASELINE)

    args = parser.parse_args()
    match args.command:
        case "ask":
            code = asyncio.run(_ask(args.prompt, args.provider, args.system, args.temperature))
        case "synth":
            code = _synth(args.n, args.seed, args.out)
        case "extract":
            document = args.path.read_text(encoding="utf-8")
            code = asyncio.run(_extract(document, args.provider, args.max_attempts))
        case "eval-extraction":
            code = asyncio.run(
                _eval_extraction(args.n, args.seed, args.provider, args.max_attempts)
            )
        case "corpus":
            code = _corpus(args.seed, args.out)
        case "rag-eval":
            code = asyncio.run(_rag_eval(args.seed, args.mode))
        case "rag-ask":
            code = asyncio.run(_rag_ask(args.question, args.seed, args.mode, args.provider, args.k))
        case "audit":
            code = asyncio.run(_audit(args.case, args.seed, args.provider))
        case "audit-eval":
            code = asyncio.run(_audit_eval(args.seed, args.provider, args.limit))
        case "agent":
            code = asyncio.run(_agent(args.case, args.seed, args.provider))
        case "agent-review":
            human = HumanDecision(action=args.action, reviewer=args.reviewer, note=args.note)
            code = asyncio.run(_agent_review(args.case, human, args.seed))
        case "agent-history":
            code = asyncio.run(_agent_history(args.case, args.seed))
        case "agent-eval":
            code = asyncio.run(_agent_eval(args.seed, args.provider, args.limit))
        case "eval-run":
            suites = [name.strip() for name in args.suites.split(",") if name.strip()]
            unknown = sorted(set(suites) - set(SUITES))
            if unknown:
                parser.error(f"unknown suites {unknown}; choose from {list(SUITES)}")
            code = asyncio.run(_eval_run(suites, args.mode, args.seed, args.limit, args.out))
        case "eval-gate":
            code = _eval_gate(args.report, args.baseline)
    raise SystemExit(code)

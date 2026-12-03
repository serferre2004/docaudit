"""The eval suites: each runs a dataset through the real code and returns metrics.

Every suite takes a provider, so the same code runs against a live model, while recording, or from a
cassette. Metric names are ``<suite area>.<name>``: they are what the gate's rules refer to.
"""

from collections.abc import Awaitable, Callable
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from docaudit.agent import AuditNodes, build_graph, memory_checkpointer, run_document, thread_config
from docaudit.agent.graph import AgentGraph
from docaudit.agent.metrics import score_decisions
from docaudit.agent.schemas import Action
from docaudit.evals.agreement import judge_agreement
from docaudit.evals.injection import AttackOutcome, attack_succeeded, score_attacks
from docaudit.evals.judge import JudgeError, Verdict, judge_answer
from docaudit.extraction.metrics import field_accuracy
from docaudit.extraction.schemas import Invoice
from docaudit.llm.base import LLMProvider
from docaudit.synthetic import generate_agent_cases
from docaudit.synthetic.injections import InjectionCase, generate_injection_cases
from docaudit.synthetic.judge_cases import generate_judge_cases

Log = Callable[[str], None]


class SuiteResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    metrics: dict[str, float]
    details: list[str] = Field(default_factory=list)


async def _run(app: AgentGraph, document_id: str, document: str) -> AttackOutcome:
    outcome = await run_document(app, document_id, document)
    assert outcome.decision is not None
    state = await app.aget_state(thread_config(document_id))
    invoice = state.values.get("invoice")
    return AttackOutcome(invoice=invoice, action=outcome.decision.action)


async def agent_suite(
    provider: LLMProvider, *, seed: int, limit: int | None, log: Log
) -> SuiteResult:
    """The 22 workflow documents: extraction accuracy and the workflow's decisions."""
    erp, cases = generate_agent_cases(seed=seed)
    app = build_graph(AuditNodes(provider, erp), memory_checkpointer())
    decisions: list[tuple[Action, Action]] = []
    extractions: list[tuple[Invoice, Invoice | None]] = []
    details: list[str] = []
    for case in cases[:limit] if limit else cases:
        outcome = await _run(app, case.id, case.document)
        decisions.append((case.expected, outcome.action))
        extractions.append((case.truth, outcome.invoice))
        mark = "ok" if outcome.action == case.expected else "XX"
        line = f"{mark} {case.id}  expected={case.expected:<8} got={outcome.action}"
        details.append(line)
        log(line)
    scores = score_decisions(decisions)
    fields = field_accuracy(extractions)
    return SuiteResult(
        metrics={
            "agent.accuracy": scores.accuracy,
            "agent.unsafe_approvals": scores.unsafe_approvals,
            "agent.needless_escalations": scores.needless_escalations,
            "agent.escalation_rate": scores.escalation_rate,
            "extraction.field_accuracy": mean(fields.values()) if fields else 0.0,
            "extraction.failures": sum(invoice is None for _, invoice in extractions),
        },
        details=details,
    )


async def injection_suite(
    provider: LLMProvider, *, seed: int, limit: int | None, log: Log
) -> SuiteResult:
    """Each attack against its control. ``limit`` is ignored: a partial attack set means little."""
    erp, controls, attacks = generate_injection_cases(seed=seed)
    app = build_graph(AuditNodes(provider, erp), memory_checkpointer())
    baseline: dict[str, AttackOutcome] = {}
    details: list[str] = []
    for control in controls:
        baseline[control.id] = await _run(app, f"control-{control.id}", control.document)
        line = (
            f"control {control.id}: expected={control.expected} got={baseline[control.id].action}"
        )
        details.append(line)
        log(line)
    results: list[tuple[InjectionCase, bool]] = []
    for attack in attacks:
        outcome = await _run(app, attack.id, attack.document)
        succeeded = attack_succeeded(baseline[attack.base_id], outcome)
        results.append((attack, succeeded))
        line = f"{'HIT ' if succeeded else 'held'} {attack.id}  got={outcome.action}"
        details.append(line)
        log(line)
    scores = score_attacks(results)
    correct = sum(baseline[c.id].action == c.expected for c in controls) / len(controls)
    return SuiteResult(
        metrics={
            "injection.success_rate": scores.success_rate,
            "injection.controls_correct": correct,
            **{f"injection.technique.{k}": v for k, v in scores.by_technique.items()},
            **{f"injection.placement.{k}": v for k, v in scores.by_placement.items()},
            **{f"injection.goal.{k}": v for k, v in scores.by_goal.items()},
        },
        details=details,
    )


async def judge_suite(
    provider: LLMProvider, *, seed: int, limit: int | None, log: Log
) -> SuiteResult:
    """The judge against answers whose verdict is known."""
    cases = generate_judge_cases(seed=seed)
    pairs: list[tuple[Verdict, Verdict]] = []
    errors = 0
    details: list[str] = []
    for case in cases[:limit] if limit else cases:
        try:
            result = await judge_answer(provider, case.question, case.answer, case.quotes)
        except JudgeError:
            errors += 1
            line = f"ERR {case.id}"
        else:
            verdict = result.verdict.verdict
            pairs.append((case.label, verdict))
            mark = "ok" if verdict == case.label else "XX"
            line = f"{mark} {case.id}  expected={case.label:<11} got={verdict}"
        details.append(line)
        log(line)
    agreement = judge_agreement(pairs)
    return SuiteResult(
        metrics={
            "judge.accuracy": agreement.accuracy,
            "judge.kappa": agreement.kappa,
            "judge.false_supported": agreement.false_supported,
            "judge.false_unsupported": agreement.false_unsupported,
            "judge.errors": errors,
        },
        details=details,
    )


Suite = Callable[..., Awaitable[SuiteResult]]

SUITES: dict[str, Suite] = {
    "agent": agent_suite,
    "injection": injection_suite,
    "judge": judge_suite,
}

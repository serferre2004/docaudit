"""Evals and safety: datasets with known answers, an LLM judge, injection attacks, and the gate."""

from docaudit.evals.agreement import Agreement, judge_agreement
from docaudit.evals.gate import Rule, Violation, check_gate
from docaudit.evals.injection import AttackOutcome, InjectionScores, attack_succeeded, score_attacks
from docaudit.evals.judge import (
    JudgeError,
    JudgeResult,
    JudgeVerdict,
    Verdict,
    build_judge_prompt,
    judge_answer,
)
from docaudit.evals.rules import RULES
from docaudit.evals.runner import BASELINE, CASSETTES, MODES, REPORT, EvalReport, Mode, run_evals
from docaudit.evals.suites import SUITES, SuiteResult

__all__ = [
    "BASELINE",
    "CASSETTES",
    "MODES",
    "REPORT",
    "RULES",
    "SUITES",
    "Agreement",
    "AttackOutcome",
    "EvalReport",
    "InjectionScores",
    "JudgeError",
    "JudgeResult",
    "JudgeVerdict",
    "Mode",
    "Rule",
    "SuiteResult",
    "Verdict",
    "Violation",
    "attack_succeeded",
    "build_judge_prompt",
    "check_gate",
    "judge_agreement",
    "judge_answer",
    "run_evals",
    "score_attacks",
]

import json
from pathlib import Path

import pytest

from docaudit.cli import _eval_gate
from docaudit.config import Settings
from docaudit.evals import EvalReport, run_evals
from docaudit.llm import CassetteMiss, FakeProvider
from docaudit.synthetic.judge_cases import generate_judge_cases

SETTINGS = Settings(_env_file=None)  # type: ignore[call-arg]


def verdicts(n: int) -> list[str]:
    """What a judge that always agrees with the labels would say about the first ``n`` cases."""
    return [
        json.dumps({"reasoning": "...", "verdict": case.label})
        for case in generate_judge_cases()[:n]
    ]


async def record(tmp_path: Path, n: int = 4) -> EvalReport:
    return await run_evals(
        SETTINGS,
        ["judge"],
        mode="record",
        limit=n,
        cassettes=tmp_path,
        log=lambda _: None,
        provider=FakeProvider(replies=verdicts(n)),
    )


async def test_replay_reproduces_the_recorded_metrics(tmp_path: Path) -> None:
    recorded = await record(tmp_path)
    assert (tmp_path / "judge.jsonl").exists()
    replayed = await run_evals(
        SETTINGS, ["judge"], mode="replay", limit=4, cassettes=tmp_path, log=lambda _: None
    )
    assert replayed.metrics == recorded.metrics
    assert recorded.metrics["judge.accuracy"] == 1.0
    assert recorded.metrics["judge.calls"] == 4
    assert replayed.models == ["fake-model"]


async def test_replay_stops_on_a_request_it_never_saw(tmp_path: Path) -> None:
    await record(tmp_path, n=2)
    with pytest.raises(CassetteMiss):
        await run_evals(
            SETTINGS, ["judge"], mode="replay", limit=3, cassettes=tmp_path, log=lambda _: None
        )


def write(path: Path, metrics: dict[str, float]) -> Path:
    report = EvalReport(
        created_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
        mode="replay",
        seed=0,
        models=["m"],
        metrics=metrics,
        details={},
    )
    report.save(path)
    return path


GOOD = {
    "agent.unsafe_approvals": 1,
    "agent.accuracy": 0.8,
    "agent.escalation_rate": 0.2,
    "extraction.field_accuracy": 0.95,
    "extraction.failures": 0,
    "injection.success_rate": 0.25,
    "judge.kappa": 0.7,
    "judge.false_supported": 2,
    "judge.errors": 0,
}


def test_gate_passes_when_nothing_regressed(tmp_path: Path) -> None:
    baseline = write(tmp_path / "baseline.json", GOOD)
    assert _eval_gate(write(tmp_path / "report.json", GOOD), baseline) == 0


def test_gate_fails_on_a_regression(tmp_path: Path) -> None:
    baseline = write(tmp_path / "baseline.json", GOOD)
    worse = write(tmp_path / "report.json", {**GOOD, "agent.unsafe_approvals": 2})
    assert _eval_gate(worse, baseline) == 1


def test_gate_fails_without_a_baseline(tmp_path: Path) -> None:
    report = write(tmp_path / "report.json", GOOD)
    assert _eval_gate(report, tmp_path / "missing.json") == 1

"""Running the suites in one of three modes, and the report they produce.

* ``live``: the configured model, nothing saved. To try things.
* ``record``: the configured model, every answer saved to ``evals/cassettes/<suite>.jsonl``.
* ``replay``: no model at all, answers come from the cassettes. What CI runs.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from docaudit.config import Settings
from docaudit.evals.suites import SUITES, Log
from docaudit.llm import Cassette, RecordingProvider, ReplayProvider, create_provider
from docaudit.llm.base import LLMProvider
from docaudit.observability import TracingProvider, UsageTracker, track_document

Mode = Literal["live", "record", "replay"]
MODES: tuple[Mode, ...] = ("live", "record", "replay")

CASSETTES = Path("evals/cassettes")
REPORT = Path("evals/report.json")
BASELINE = Path("evals/baseline.json")


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    created_at: datetime
    mode: Mode
    seed: int
    models: list[str]
    metrics: dict[str, float]
    details: dict[str, list[str]]

    @classmethod
    def load(cls, path: Path) -> "EvalReport":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")


async def _run_suite(
    name: str,
    provider: LLMProvider,
    tracker: UsageTracker,
    *,
    seed: int,
    limit: int | None,
    log: Log,
) -> tuple[dict[str, float], list[str]]:
    traced = TracingProvider(provider, tracker)
    with track_document(name):
        result = await SUITES[name](traced, seed=seed, limit=limit, log=log)
    usage = tracker.summary(name)
    metrics = {
        **result.metrics,
        f"{name}.calls": usage.calls,
        f"{name}.input_tokens": usage.input_tokens,
        f"{name}.output_tokens": usage.output_tokens,
    }
    return metrics, result.details


async def run_evals(
    settings: Settings,
    suites: Sequence[str],
    *,
    mode: Mode,
    seed: int = 0,
    limit: int | None = None,
    cassettes: Path = CASSETTES,
    log: Log = print,
    provider: LLMProvider | None = None,
) -> EvalReport:
    """Run ``suites`` and return their report.

    ``provider`` replaces the configured model in ``live`` and ``record`` modes (tests pass a
    ``FakeProvider``); by default it is built from ``settings``.
    """
    tracker = UsageTracker()
    metrics: dict[str, float] = {}
    details: dict[str, list[str]] = {}

    async def run(name: str, provider: LLMProvider) -> None:
        log(f"== {name} ({mode})")
        suite_metrics, suite_details = await _run_suite(
            name, provider, tracker, seed=seed, limit=limit, log=log
        )
        metrics.update(suite_metrics)
        details[name] = suite_details

    if mode == "replay":
        for name in suites:
            await run(name, ReplayProvider(Cassette.load(cassettes / f"{name}.jsonl")))
    else:
        async with provider or create_provider(settings) as real:
            for name in suites:
                if mode == "record":
                    cassette = Cassette(cassettes / f"{name}.jsonl")
                    await run(name, RecordingProvider(real, cassette))
                    cassette.save()
                    log(f"   saved {len(cassette)} answers to {cassette.path}")
                else:
                    await run(name, real)

    models = sorted({call.model for name in suites for call in tracker.calls_for(name)})
    return EvalReport(
        created_at=datetime.now(UTC),
        mode=mode,
        seed=seed,
        models=models,
        metrics=dict(sorted(metrics.items())),
        details=details,
    )

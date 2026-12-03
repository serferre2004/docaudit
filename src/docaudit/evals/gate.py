"""The regression gate.

A metric on its own says nothing: is 77% accuracy good? The gate compares this run with the
BASELINE, the last report someone looked at and accepted, and fails the build when a metric got
worse by more than its tolerance or crossed a hard limit. The baseline only moves on purpose, in a
commit of its own that says why.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EPSILON = 1e-9
"""Float noise: ``0.1 + 0.2`` is not ``0.3``. Differences this small are not regressions."""


class Rule(BaseModel):
    """What one metric must satisfy."""

    model_config = ConfigDict(frozen=True)

    metric: str
    higher_is_better: bool
    tolerance: float = Field(0.0, ge=0, description="How much worse than the baseline is still OK")
    limit: float | None = Field(
        None, description="A hard floor (higher_is_better) or ceiling, whatever the baseline says"
    )


class Violation(BaseModel):
    """One reason to fail the build."""

    model_config = ConfigDict(frozen=True)

    metric: str
    kind: Literal["missing", "limit", "regression"]
    detail: str


def check_gate(
    current: Mapping[str, float], baseline: Mapping[str, float], rules: Sequence[Rule]
) -> list[Violation]:
    """Every way ``current`` breaks ``rules``, in rule order. An empty list means it passes.

    Requirements:
      * A ruled metric missing from ``current`` is a ``missing`` violation, and nothing else is
        checked for that rule. A suite that silently stops reporting must not pass.
      * ``limit``: with ``higher_is_better``, below the limit is a ``limit`` violation; otherwise,
        above it.
      * Regression, only if ``baseline`` has the metric: with ``higher_is_better``, below
        ``baseline - tolerance`` is a ``regression``; otherwise, above ``baseline + tolerance``.
      * One rule can give both a ``limit`` and a ``regression`` violation.
      * Allow ``EPSILON`` of float noise in every comparison.
      * Metrics no rule mentions are not checked.
      * ``detail`` is for a person reading the CI log: say the value and what it was compared
        with, e.g. ``"0.700 < baseline 0.773 - tolerance 0.050"``.
    """
    violations: list[Violation] = []
    for rule in rules:
        if rule.metric not in current:
            violations.append(Violation(metric=rule.metric, kind="missing", detail="not reported"))
            continue
        value = current[rule.metric]
        if rule.limit is not None:
            if rule.higher_is_better and value < rule.limit - EPSILON:
                detail = f"{value:.3f} < limit {rule.limit:.3f}"
                violations.append(Violation(metric=rule.metric, kind="limit", detail=detail))
            if not rule.higher_is_better and value > rule.limit + EPSILON:
                detail = f"{value:.3f} > limit {rule.limit:.3f}"
                violations.append(Violation(metric=rule.metric, kind="limit", detail=detail))
        if rule.metric in baseline:
            base = baseline[rule.metric]
            if rule.higher_is_better and value < base - rule.tolerance - EPSILON:
                detail = f"{value:.3f} < baseline {base:.3f} - tolerance {rule.tolerance:.3f}"
                violations.append(Violation(metric=rule.metric, kind="regression", detail=detail))
            if not rule.higher_is_better and value > base + rule.tolerance + EPSILON:
                detail = f"{value:.3f} > baseline {base:.3f} + tolerance {rule.tolerance:.3f}"
                violations.append(Violation(metric=rule.metric, kind="regression", detail=detail))
    return violations

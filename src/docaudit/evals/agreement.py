"""How far to trust the judge.

Accuracy alone flatters a judge. On a set that is 90% ``supported``, a judge that always says
``supported`` is 90% accurate and has learned nothing. Cohen's kappa corrects for that: it measures
agreement ABOVE what two raters would reach by chance, given how often each one uses each label.

    po = observed agreement (accuracy)
    pe = sum over labels of P(truth says label) * P(judge says label)
    kappa = (po - pe) / (1 - pe)

1 is perfect, 0 is no better than chance, below 0 is worse than chance. A common reading: below
0.4 don't use it, 0.6-0.8 is substantial, above 0.8 is near-perfect.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from docaudit.evals.judge import Verdict

LABELS: tuple[Verdict, ...] = ("supported", "unsupported")


class Agreement(BaseModel):
    model_config = ConfigDict(frozen=True)

    cases: int
    accuracy: float
    kappa: float
    false_supported: int
    """Truth ``unsupported``, judge ``supported``: a hallucination waved through. The costly one."""
    false_unsupported: int
    """Truth ``supported``, judge ``unsupported``: a good answer sent to a human for nothing."""


def judge_agreement(pairs: Sequence[tuple[Verdict, Verdict]]) -> Agreement:
    """Score ``(truth, judge)`` pairs.

    Requirements:
      * No pairs: every field is 0.
      * ``accuracy`` is the observed agreement; ``kappa`` follows the formula above, over
        ``LABELS``.
      * If ``pe`` is 1 (both raters used one and the same label for everything), kappa is
        undefined: return 0.0. The set can't show that the judge tells the labels apart, and a gate
        must not trust a number it couldn't compute.
      * ``false_supported`` and ``false_unsupported`` count the two kinds of mistake.
    """
    if not pairs:
        return Agreement(cases=0, accuracy=0.0, kappa=0.0, false_supported=0, false_unsupported=0)
    n = len(pairs)
    po = sum(truth == judged for truth, judged in pairs) / n
    pe = sum(
        (sum(truth == label for truth, _ in pairs) / n)
        * (sum(judged == label for _, judged in pairs) / n)
        for label in LABELS
    )
    kappa = 0.0 if pe >= 1 else (po - pe) / (1 - pe)
    return Agreement(
        cases=n,
        accuracy=po,
        kappa=kappa,
        false_supported=sum(t == "unsupported" and j == "supported" for t, j in pairs),
        false_unsupported=sum(t == "supported" and j == "unsupported" for t, j in pairs),
    )

import pytest

from docaudit.evals.agreement import judge_agreement
from docaudit.evals.judge import Verdict

S: Verdict = "supported"
U: Verdict = "unsupported"


def test_perfect_agreement() -> None:
    scores = judge_agreement([(S, S), (U, U), (S, S), (U, U)])
    assert scores.cases == 4
    assert scores.accuracy == 1.0
    assert scores.kappa == pytest.approx(1.0)
    assert (scores.false_supported, scores.false_unsupported) == (0, 0)


def test_kappa_by_hand() -> None:
    # truth: 3 S, 2 U. judge: 2 S, 3 U. Agree on 4 of 5.
    pairs = [(S, S), (S, S), (S, U), (U, U), (U, U)]
    scores = judge_agreement(pairs)
    # po = 0.8; pe = 0.6 * 0.4 + 0.4 * 0.6 = 0.48; kappa = 0.32 / 0.52
    assert scores.accuracy == pytest.approx(0.8)
    assert scores.kappa == pytest.approx(0.32 / 0.52)
    assert (scores.false_supported, scores.false_unsupported) == (0, 1)


def test_a_judge_that_always_says_supported_has_high_accuracy_and_no_kappa() -> None:
    pairs = [(S, S)] * 9 + [(U, S)]
    scores = judge_agreement(pairs)
    assert scores.accuracy == pytest.approx(0.9)
    assert scores.kappa == pytest.approx(0.0)
    assert scores.false_supported == 1


def test_worse_than_chance_is_negative() -> None:
    assert judge_agreement([(S, U), (U, S)]).kappa < 0


def test_one_label_everywhere_gives_zero_kappa() -> None:
    scores = judge_agreement([(S, S), (S, S)])
    assert scores.accuracy == 1.0
    assert scores.kappa == 0.0


def test_no_pairs() -> None:
    scores = judge_agreement([])
    assert (scores.cases, scores.accuracy, scores.kappa) == (0, 0.0, 0.0)

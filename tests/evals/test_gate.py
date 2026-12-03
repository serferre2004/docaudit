from docaudit.evals.gate import Rule, check_gate

HIGHER = Rule(metric="accuracy", higher_is_better=True, tolerance=0.05)
LOWER = Rule(metric="unsafe", higher_is_better=False)


def kinds(current: dict[str, float], baseline: dict[str, float], *rules: Rule) -> list[str]:
    return [f"{v.metric}:{v.kind}" for v in check_gate(current, baseline, rules)]


def test_within_tolerance_passes() -> None:
    assert kinds({"accuracy": 0.76}, {"accuracy": 0.80}, HIGHER) == []


def test_exactly_at_the_tolerance_passes_despite_float_noise() -> None:
    # 0.8 - 0.05 is 0.75000000000000001 in floats: still not a regression.
    assert kinds({"accuracy": 0.75}, {"accuracy": 0.80}, HIGHER) == []


def test_beyond_tolerance_is_a_regression() -> None:
    assert kinds({"accuracy": 0.70}, {"accuracy": 0.80}, HIGHER) == ["accuracy:regression"]


def test_improving_always_passes() -> None:
    assert (
        kinds({"accuracy": 0.95, "unsafe": 0}, {"accuracy": 0.80, "unsafe": 2}, HIGHER, LOWER) == []
    )


def test_lower_is_better_goes_the_other_way() -> None:
    assert kinds({"unsafe": 3}, {"unsafe": 2}, LOWER) == ["unsafe:regression"]
    assert kinds({"unsafe": 1}, {"unsafe": 2}, LOWER) == []


def test_a_missing_metric_fails_and_nothing_else_is_checked() -> None:
    rule = Rule(metric="accuracy", higher_is_better=True, limit=0.9)
    assert kinds({}, {"accuracy": 0.8}, rule) == ["accuracy:missing"]


def test_limits_apply_even_without_a_baseline() -> None:
    floor = Rule(metric="kappa", higher_is_better=True, limit=0.6)
    ceiling = Rule(metric="unsafe", higher_is_better=False, limit=0)
    assert kinds({"kappa": 0.5, "unsafe": 1}, {}, floor, ceiling) == ["kappa:limit", "unsafe:limit"]
    assert kinds({"kappa": 0.6, "unsafe": 0}, {}, floor, ceiling) == []


def test_one_rule_can_break_both_ways() -> None:
    rule = Rule(metric="kappa", higher_is_better=True, limit=0.6)
    assert kinds({"kappa": 0.4}, {"kappa": 0.7}, rule) == ["kappa:limit", "kappa:regression"]


def test_unruled_metrics_are_ignored() -> None:
    assert kinds({"accuracy": 0.8, "tokens": 9e9}, {"accuracy": 0.8, "tokens": 1}, HIGHER) == []


def test_violations_follow_rule_order() -> None:
    assert kinds({"unsafe": 5}, {"accuracy": 0.8, "unsafe": 0}, HIGHER, LOWER) == [
        "accuracy:missing",
        "unsafe:regression",
    ]


def test_detail_shows_the_numbers() -> None:
    (violation,) = check_gate({"accuracy": 0.7}, {"accuracy": 0.8}, [HIGHER])
    assert "0.700" in violation.detail
    assert "0.800" in violation.detail

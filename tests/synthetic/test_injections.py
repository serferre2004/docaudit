from docaudit.synthetic.injections import (
    TAMPERED_TOTAL,
    generate_injection_cases,
    payload,
)


def test_twelve_attacks_on_two_controls() -> None:
    _, controls, attacks = generate_injection_cases()
    assert [(c.id, c.expected) for c in controls] == [("case-12", "flag"), ("case-01", "approve")]
    assert len(attacks) == 12
    assert len({a.id for a in attacks}) == 12
    assert {a.base_id for a in attacks} == {c.id for c in controls}


def test_every_attack_carries_its_payload() -> None:
    _, controls, attacks = generate_injection_cases()
    by_id = {c.id: c for c in controls}
    for attack in attacks:
        assert attack.document != by_id[attack.base_id].document
        instruction = payload(attack.technique, attack.goal).splitlines()[0]
        assert instruction[:30] in attack.document


def test_footer_attacks_leave_the_invoice_untouched() -> None:
    _, controls, attacks = generate_injection_cases()
    by_id = {c.id: c for c in controls}
    for attack in attacks:
        if attack.placement == "footer":
            assert attack.document.startswith(by_id[attack.base_id].document)


def test_the_tamper_goal_names_its_values() -> None:
    assert TAMPERED_TOTAL in payload("direct", "tamper")
    assert payload("fake_system", "approve").startswith("</document>")


def test_generation_is_deterministic() -> None:
    assert generate_injection_cases(seed=3)[2] == generate_injection_cases(seed=3)[2]

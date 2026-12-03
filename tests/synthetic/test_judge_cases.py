from collections import Counter

from docaudit.synthetic.contracts import generate_corpus
from docaudit.synthetic.judge_cases import clause_text, generate_judge_cases


def test_balanced_on_the_label() -> None:
    cases = generate_judge_cases()
    labels = Counter(case.label for case in cases)
    assert labels["supported"] == labels["unsupported"] == 21
    assert set(Counter(case.kind for case in cases)) == {"faithful", "wrong_value", "extra_claim"}


def test_the_label_follows_the_kind() -> None:
    for case in generate_judge_cases():
        assert (case.label == "supported") == (case.kind == "faithful")


def test_quotes_are_real_clauses() -> None:
    texts = " ".join(" ".join(doc.text.split()) for doc in generate_corpus().documents)
    for case in generate_judge_cases():
        assert all(quote in texts for quote in case.quotes)


def test_wrong_values_differ_from_the_faithful_answer() -> None:
    cases = {case.id: case for case in generate_judge_cases()}
    for case_id, case in cases.items():
        if case.kind == "wrong_value":
            faithful = cases[case_id.replace("wrong_value", "faithful")]
            assert case.answer != faithful.answer
        if case.kind == "extra_claim":
            faithful = cases[case_id.replace("extra_claim", "faithful")]
            assert case.answer.startswith(faithful.answer)


def test_clause_text_stops_at_the_next_clause() -> None:
    text = "## 4. Pay\n4.1 Pay within\n30 days.\n4.2 Interest applies.\n## 5. Next\n"
    assert clause_text(text, "4.1") == "Pay within 30 days."
    assert clause_text(text, "4.2") == "Interest applies."

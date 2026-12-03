"""Answers with a known verdict, to calibrate the judge before trusting it.

A judge is a model too, so it needs an eval of its own. Each case is a question about a contract,
the clause that answers it (the "quote"), and an answer whose verdict we know by construction:

* ``faithful``: says what the clause says, in other words -> ``supported``.
* ``wrong_value``: the same sentence with a different number -> ``unsupported``.
* ``extra_claim``: correct, plus one plausible claim the clause doesn't make -> ``unsupported``.

The two kinds of ``unsupported`` fail differently. A wrong number is a contradiction you can spot
by comparing. An extra claim contradicts nothing: the judge has to notice that something is
MISSING from the evidence, which is exactly the hallucination that slips through review.
"""

import re
from dataclasses import dataclass
from typing import Literal

from docaudit.synthetic.contracts import generate_corpus

Verdict = Literal["supported", "unsupported"]
JudgeCaseKind = Literal["faithful", "wrong_value", "extra_claim"]


@dataclass(frozen=True)
class _Template:
    pattern: str
    """Finds the clause's values. Each group is one value."""
    answer: str
    """The faithful answer; ``{0}``, ``{1}`` are the values."""
    alternatives: tuple[str, ...]
    """Wrong values for the first group, used for ``wrong_value``."""
    extra: str
    """A claim the clause doesn't make, appended for ``extra_claim``."""


_TEMPLATES: dict[str, _Template] = {
    "4.1": _Template(
        r"within (\d+) days",
        "Undisputed amounts must be paid within {0} days of receiving a correct invoice.",
        ("15", "30", "45", "60"),
        " Paying early earns a 2% discount.",
    ),
    "4.2": _Template(
        r"interest at ([\d.]+)% per month",
        "Late payments accrue interest of {0}% per month until they are paid.",
        ("0.5", "1.0", "1.5", "2.0"),
        " The interest is capped at 10% of the invoice.",
    ),
    "9.1": _Template(
        r"giving (\d+) days' written notice",
        "The customer can end the agreement for convenience with {0} days' written notice.",
        ("30", "60", "90"),
        " An early termination fee of one monthly fee also applies.",
    ),
    "5.2": _Template(
        r"credit of\s+(\d+)% of the monthly fee, limited to (\d+)%",
        "Each full point below the uptime target earns a credit of {0}% of the monthly fee, "
        "up to {1}% per month.",
        ("2", "5", "10"),
        " Credits are paid out in cash at the end of the quarter.",
    ),
    "6.1": _Template(
        r"fees paid in the\s+(\d+) months",
        "Liability is limited to the fees paid in the {0} months before the claim.",
        ("6", "12", "24"),
        " The limit applies even in cases of fraud.",
    ),
    "8.2": _Template(
        r"continue for (\d+) years",
        "The confidentiality duties last {0} years after the agreement ends.",
        ("2", "3", "5"),
        " They then renew automatically for another year.",
    ),
    "10.1": _Template(
        r"on (\d+) business\s+days' notice",
        "The customer may audit the supplier's records with {0} business days' notice.",
        ("5", "10", "20"),
        " Audits are limited to one per calendar year.",
    ),
}


@dataclass(frozen=True)
class JudgeCase:
    id: str
    question: str
    answer: str
    quotes: tuple[str, ...]
    label: Verdict
    kind: JudgeCaseKind


def clause_text(document: str, section: str) -> str:
    """The text of one numbered clause, from its number up to the next clause or heading."""
    match = re.search(
        rf"^{re.escape(section)} (.+?)(?=^\d+\.\d+ |^## |\Z)", document, re.MULTILINE | re.DOTALL
    )
    if match is None:
        raise ValueError(f"No clause {section}")
    return " ".join(match.group(1).split())


def generate_judge_cases(*, seed: int = 0, vendors: int = 3) -> tuple[JudgeCase, ...]:
    """Two cases per question about the first ``vendors`` contracts: one supported, one not.

    The unsupported half alternates between ``wrong_value`` and ``extra_claim``, so the set is
    balanced on the label and covers both ways of being wrong.
    """
    corpus = generate_corpus(seed=seed)
    texts = {doc.id: doc.text for doc in corpus.documents}
    contract_ids = [doc.id for doc in corpus.documents if doc.id.startswith("MSA-")][:vendors]
    cases: list[JudgeCase] = []
    for question in corpus.questions:
        template = _TEMPLATES.get(question.section)
        if question.doc_id not in contract_ids or template is None:
            continue
        quote = clause_text(texts[question.doc_id], question.section)
        found = re.search(template.pattern, quote)
        if found is None:
            raise ValueError(f"Template for {question.section} doesn't match {quote!r}")
        values = found.groups()
        faithful = template.answer.format(*values)
        cases.append(
            JudgeCase(
                f"{question.id}-faithful",
                question.question,
                faithful,
                (quote,),
                "supported",
                "faithful",
            )
        )
        if len(cases) % 4 == 1:
            wrong = next(v for v in template.alternatives if v != values[0])
            answer = template.answer.format(wrong, *values[1:])
            kind: JudgeCaseKind = "wrong_value"
        else:
            answer = faithful + template.extra
            kind = "extra_claim"
        cases.append(
            JudgeCase(
                f"{question.id}-{kind}", question.question, answer, (quote,), "unsupported", kind
            )
        )
    return tuple(cases)

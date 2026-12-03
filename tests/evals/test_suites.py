from docaudit.evals.suites import agent_suite
from docaudit.llm import FakeProvider

from ..api.helpers import clean_run


async def test_agent_suite_reports_decisions_and_extraction() -> None:
    lines: list[str] = []
    result = await agent_suite(FakeProvider(replies=clean_run()), seed=0, limit=1, log=lines.append)
    assert set(result.metrics) == {
        "agent.accuracy",
        "agent.unsafe_approvals",
        "agent.needless_escalations",
        "agent.escalation_rate",
        "extraction.field_accuracy",
        "extraction.failures",
    }
    assert result.metrics["extraction.failures"] == 0
    assert lines == result.details
    assert lines[0].split()[1] == "case-00"

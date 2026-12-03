"""Record a model's answers once, replay them anywhere.

CI has no model: no GPU, no Ollama, no API key, and it must give the same answer every run. So the
evals run against the real model on your machine in ``record`` mode, which saves every answer in a
"cassette" (a JSONL file), and CI replays them in ``replay`` mode, in seconds and for free.

Each answer is stored under a key: the hash of EVERYTHING the model was sent (system, messages,
temperature, max_tokens, schema, tools). In replay, the code under test builds its requests again,
and each one must hash to a recorded key. So:

* Change the policy, a tool or the parsing, and replay shows its effect on the metrics: the model's
  answers are the same, what your code does with them is not.
* Change a prompt and the key no longer matches: replay stops with ``CassetteMiss``. That is on
  purpose. A prompt change needs new answers from a real model, so you record again, and the gate
  then judges the new numbers.

What it can't see: a hosted model that changes behind the same name. Only a new recording shows it.
"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from docaudit.llm.base import LLMProvider
from docaudit.llm.types import LLMResponse, Message, ToolDefinition


class CassetteMiss(Exception):
    """Replay was asked something that was never recorded.

    Deliberately NOT an ``LLMError``: the nodes turn some failures into escalations, and a missing
    answer must stop the run loudly instead of quietly changing a metric.
    """


def request_key(
    messages: Sequence[Message],
    *,
    system: str | None,
    temperature: float | None,
    max_tokens: int,
    response_schema: dict[str, Any] | None,
    tools: Sequence[ToolDefinition] | None,
) -> str:
    """A stable hash of one request. Same request, same key, on any machine."""
    payload = {
        "system": system,
        "messages": [m.model_dump(mode="json") for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_schema": response_schema,
        "tools": [t.model_dump(mode="json") for t in tools] if tools is not None else None,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _label(messages: Sequence[Message]) -> str:
    """A short hint of what the request was about, so a cassette can be read by a person."""
    for message in reversed(messages):
        if message.content:
            return " ".join(message.content.split())[:100]
    return ""


class Cassette:
    """The answers of one suite, in the order they were recorded.

    The same request can legitimately be sent twice (two identical documents, a retry). Each key
    keeps a list, and replay hands its answers out in order, so a replay sees exactly what the
    recording saw.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._answers: dict[str, list[LLMResponse]] = defaultdict(list)
        self._served: dict[str, int] = defaultdict(int)
        self._lines: list[str] = []

    @classmethod
    def load(cls, path: Path) -> "Cassette":
        cassette = cls(path)
        if not path.exists():
            raise FileNotFoundError(f"No cassette at {path}. Record one first: make eval-record")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                cassette._answers[entry["key"]].append(
                    LLMResponse.model_validate(entry["response"])
                )
        return cassette

    def __len__(self) -> int:
        return sum(len(answers) for answers in self._answers.values())

    def add(self, key: str, label: str, response: LLMResponse) -> None:
        self._answers[key].append(response)
        entry = {"key": key, "label": label, "response": response.model_dump(mode="json")}
        self._lines.append(json.dumps(entry, ensure_ascii=False, sort_keys=True))

    def next_answer(self, key: str) -> LLMResponse | None:
        answers = self._answers.get(key)
        if not answers:
            return None
        index = min(self._served[key], len(answers) - 1)
        self._served[key] += 1
        return answers[index]

    def save(self) -> None:
        """Write what was recorded in this session, replacing the old file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(self._lines) + ("\n" if self._lines else "")
        self.path.write_text(text, encoding="utf-8", newline="\n")


class _Passthrough:
    name: str

    async def aclose(self) -> None:
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class RecordingProvider(_Passthrough):
    """Forwards every call to ``inner`` and records the answer. Call ``cassette.save()`` after."""

    def __init__(self, inner: LLMProvider, cassette: Cassette) -> None:
        self.inner = inner
        self.cassette = cassette
        self.name = inner.name

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(
            messages,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            response_schema=response_schema,
            tools=tools,
        )
        key = request_key(
            messages,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            response_schema=response_schema,
            tools=tools,
        )
        self.cassette.add(key, _label(messages), response)
        return response


class ReplayProvider(_Passthrough):
    """Answers from a cassette. Never touches the network."""

    def __init__(self, cassette: Cassette, name: str = "replay") -> None:
        self.cassette = cassette
        self.name = name

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        key = request_key(
            messages,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            response_schema=response_schema,
            tools=tools,
        )
        answer = self.cassette.next_answer(key)
        if answer is None:
            raise CassetteMiss(
                f"{self.cassette.path.name} has no answer for request {key} "
                f"({_label(messages)[:60]!r}). A prompt, schema or tool changed since it was "
                "recorded: run `make eval-record` with a real model."
            )
        return answer

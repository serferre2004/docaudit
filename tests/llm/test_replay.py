from pathlib import Path

import pytest

from docaudit.llm import (
    Cassette,
    CassetteMiss,
    FakeProvider,
    LLMError,
    Message,
    RecordingProvider,
    ReplayProvider,
    ToolDefinition,
    request_key,
)

HELLO = [Message(role="user", content="hello")]


def key(**overrides: object) -> str:
    args: dict[str, object] = {
        "system": "sys",
        "temperature": 0.0,
        "max_tokens": 10,
        "response_schema": {"b": 1, "a": 2},
        "tools": None,
    }
    args.update(overrides)
    return request_key(HELLO, **args)  # type: ignore[arg-type]


def test_the_key_is_stable_and_ignores_dict_order() -> None:
    assert key() == key()
    assert key() == key(response_schema={"a": 2, "b": 1})


@pytest.mark.parametrize(
    "change",
    [
        {"system": "other"},
        {"temperature": None},
        {"max_tokens": 11},
        {"response_schema": None},
        {"tools": [ToolDefinition(name="t", description="d", input_schema={})]},
    ],
)
def test_anything_sent_changes_the_key(change: dict[str, object]) -> None:
    assert key(**change) != key()


async def test_what_is_recorded_replays_identically(tmp_path: Path) -> None:
    path = tmp_path / "suite.jsonl"
    cassette = Cassette(path)
    async with RecordingProvider(FakeProvider(replies=["one", "two"]), cassette) as recorder:
        first = await recorder.complete(HELLO, system="s")
        second = await recorder.complete([Message(role="user", content="bye")], system="s")
    cassette.save()

    replay = ReplayProvider(Cassette.load(path))
    assert await replay.complete(HELLO, system="s") == first
    assert await replay.complete([Message(role="user", content="bye")], system="s") == second


async def test_the_same_request_twice_replays_in_order(tmp_path: Path) -> None:
    path = tmp_path / "suite.jsonl"
    cassette = Cassette(path)
    recorder = RecordingProvider(FakeProvider(replies=["first", "second"]), cassette)
    await recorder.complete(HELLO)
    await recorder.complete(HELLO)
    cassette.save()

    replay = ReplayProvider(Cassette.load(path))
    assert [(await replay.complete(HELLO)).text for _ in range(3)] == ["first", "second", "second"]


async def test_an_unrecorded_request_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "suite.jsonl"
    Cassette(path).save()
    replay = ReplayProvider(Cassette.load(path))
    with pytest.raises(CassetteMiss, match="make eval-record") as error:
        await replay.complete(HELLO)
    assert not isinstance(error.value, LLMError), "the nodes would turn it into an escalation"


def test_a_missing_cassette_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make eval-record"):
        Cassette.load(tmp_path / "nope.jsonl")


async def test_recording_starts_from_scratch(tmp_path: Path) -> None:
    path = tmp_path / "suite.jsonl"
    old = Cassette(path)
    await RecordingProvider(FakeProvider(replies=["old"]), old).complete(HELLO)
    old.save()
    new = Cassette(path)
    await RecordingProvider(FakeProvider(replies=["new"]), new).complete(HELLO)
    new.save()
    assert len(Cassette.load(path)) == 1

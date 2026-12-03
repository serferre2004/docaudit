"""Getting a JSON object out of LLM text.

Even when told "reply with JSON only", models wrap it in Markdown fences or add a sentence
before or after. This is the tolerant step between "text the model wrote" and "data we validate".
"""

from json import JSONDecodeError, JSONDecoder
from typing import Any

from docaudit.extraction.schemas import ExtractionError


def parse_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON *object* found in ``text``.

    Accepts a bare object, an object inside a Markdown fence, or one surrounded by prose
    (``'Sure! {"a": 1} Hope this helps.'``). Only the first JSON value counts:
    ``'{"a": 1} and {"b": 2}'`` gives ``{"a": 1}``, and ``'[{"a": 1}]'`` is an error because
    that value is a list.

    Raises ``ExtractionError`` when there is no JSON value, it is malformed, or it is not an
    object; ``json.JSONDecodeError`` never escapes. The message says what went wrong, because it
    is fed back to the model to repair its answer.

    A pure function, built on ``json.JSONDecoder.raw_decode``.
    """
    brace_index = text.find("{")
    bracket_index = text.find("[")
    if brace_index == -1 or (bracket_index != -1 and bracket_index < brace_index):
        raise ExtractionError("No JSON object found")
    decoder = JSONDecoder()
    try:
        obj: dict[str, Any] = {}
        obj, _ = decoder.raw_decode(text, idx=brace_index)
        return obj
    except JSONDecodeError as e:
        raise ExtractionError(f"JSON decoding error: {e.msg}") from e

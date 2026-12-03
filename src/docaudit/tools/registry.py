"""The boundary between what the model asks for and what actually runs.

A tool call is untrusted input. The model can invent a tool, leave out an argument or send the
wrong type, so nothing reaches a handler until it has been checked here.
"""

import json
from collections.abc import Sequence

from pydantic import ValidationError

from docaudit.extraction.prompts import format_validation_error
from docaudit.llm.types import ToolCall, ToolDefinition, ToolResult
from docaudit.tools.schemas import Tool, ToolError


class ToolRegistry:
    """Holds the available tools and runs them on request.

    * Two tools with the same name raise ``ValueError``.
    * ``definitions`` has one ``ToolDefinition`` per tool, with its input model's JSON schema.
    * ``execute(call)`` returns a ``ToolResult``: the handler's dict as JSON on success, and
      ``is_error=True`` for an unknown tool (listing the available ones), for arguments that
      fail validation (the handler doesn't run), or for a ``ToolError``.
    * Any other exception propagates. A bug in our code is not the model's mistake, and sending
      it back would hide the bug and leak internals to the model.

    Why return errors instead of raising? The model can read an error and correct itself on the
    next turn, the same idea as the extraction repair loop.
    """

    def __init__(self, tools: Sequence[Tool]) -> None:
        self.tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self.tools:
                raise ValueError(f"There is more than one tool named {tool.name}")
            self.tools[tool.name] = tool

    @property
    def definitions(self) -> list[ToolDefinition]:
        tool_defs = []
        for name, tool in self.tools.items():
            definition = ToolDefinition(
                name=name,
                description=tool.description,
                input_schema=tool.input_model.model_json_schema(),
            )
            tool_defs.append(definition)
        return tool_defs

    def execute(self, call: ToolCall) -> ToolResult:
        tool = self.tools.get(call.name, None)
        if tool is None:
            names = ", ".join(self.tools)
            content = f"Unknown tool {call.name!r}. Available tools: {names}"
            return ToolResult(tool_call_id=call.id, name=call.name, content=content, is_error=True)
        # Two separate try blocks: only the model's arguments are validated here. A
        # ValidationError raised INSIDE a handler is our bug and must propagate.
        try:
            args_obj = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            content = format_validation_error(exc)
            return ToolResult(tool_call_id=call.id, name=call.name, content=content, is_error=True)
        try:
            result = tool.handler(args_obj)
        except ToolError as exc:
            return ToolResult(tool_call_id=call.id, name=call.name, content=str(exc), is_error=True)
        content = json.dumps(result, default=str)
        return ToolResult(tool_call_id=call.id, name=call.name, content=content)

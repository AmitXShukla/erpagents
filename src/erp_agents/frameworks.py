"""The same agent in a framework (chapter 24).

Our Agent class is about 60 lines, so you can see every step. Frameworks
such as Pydantic AI, the OpenAI Agents SDK, LangGraph and AutoGen give you
the same loop with more built in: retries, streaming, typed outputs,
tracing and many model providers.

This module connects our pieces to Pydantic AI (package pydantic-ai-slim):

- pydantic_ai_tools(toolbox): our tools as Pydantic AI tools, with the same
  JSON Schema and the same ToolBox.call (so errors still come back as data).
- standin_function_model(): the stand-in model wrapped in Pydantic AI's
  FunctionModel, so the book can run a framework agent with no network.
  With a real model you pass a model name instead, for example
  "ollama:qwen3" or "anthropic:<model>" (see chapter 4 and chapter 28).
- run_async(coro): runs an async call from normal code, also inside a
  Jupyter or Quarto notebook, where an event loop is already running.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import Any

# The framework prints a banner and checks for updates over the network.
# The book builds offline, so we switch both off before it is imported.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from .standin import StandInModel  # noqa: E402
from .tools import ToolBox  # noqa: E402


def run_async(coro):
    """Run a coroutine and return its result, with or without a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def worker():
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as e:        # pass the error back to the caller
            box["error"] = e

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def pydantic_ai_tools(toolbox: ToolBox) -> list:
    """Our tools as Pydantic AI tools. The framework sends the arguments;
    our ToolBox checks them and runs the function."""
    from pydantic_ai import Tool as PTool

    out = []
    for t in toolbox.tools.values():
        def call(_name=t.name, **kwargs):
            return toolbox.call(_name, kwargs)
        out.append(PTool.from_schema(call, name=t.name, description=t.schema()["description"],
                                     json_schema=t.parameters))
    return out


def to_our_messages(messages: list, instructions: str | None = None) -> list[dict]:
    """Pydantic AI's message objects as the plain dicts our models read."""
    from pydantic_ai.messages import (ModelRequest, ModelResponse, RetryPromptPart, SystemPromptPart,
                                      TextPart, ToolCallPart, ToolReturnPart, UserPromptPart)

    out: list[dict] = []
    if instructions:
        out.append({"role": "system", "content": instructions})
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, SystemPromptPart):
                    out.append({"role": "system", "content": p.content})
                elif isinstance(p, UserPromptPart):
                    out.append({"role": "user", "content": p.content if isinstance(p.content, str)
                                else str(p.content)})
                elif isinstance(p, ToolReturnPart):
                    out.append({"role": "tool", "tool_call_id": p.tool_call_id, "name": p.tool_name,
                                "content": p.model_response_str()})
                elif isinstance(p, RetryPromptPart):
                    out.append({"role": "tool", "tool_call_id": p.tool_call_id, "name": p.tool_name or "",
                                "content": json.dumps({"error": p.model_response()})})
        elif isinstance(m, ModelResponse):
            text = "".join(p.content for p in m.parts if isinstance(p, TextPart))
            calls = [{"id": p.tool_call_id, "name": p.tool_name, "arguments": p.args_as_dict()}
                     for p in m.parts if isinstance(p, ToolCallPart)]
            msg: dict = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    return out


def standin_function_model(model: StandInModel | None = None):
    """The stand-in model (or any of our ChatModels) inside Pydantic AI's FunctionModel."""
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    ours = model or StandInModel()

    def respond(messages: list, info: AgentInfo) -> ModelResponse:
        tools = [{"name": t.name, "description": t.description or "", "parameters": t.parameters_json_schema}
                 for t in info.function_tools]
        reply = ours.chat(to_our_messages(messages, info.instructions), tools)
        if reply.tool_calls:
            return ModelResponse(parts=[ToolCallPart(c.name, c.arguments, tool_call_id=c.id)
                                        for c in reply.tool_calls])
        return ModelResponse(parts=[TextPart(reply.content)])

    return FunctionModel(respond, model_name=ours.name)


def framework_steps(run_result) -> list[dict]:
    """The tool calls and the answer of a Pydantic AI run, as simple rows."""
    from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart

    rows = []
    for m in run_result.all_messages():
        if isinstance(m, ModelResponse):
            for p in m.parts:
                if isinstance(p, ToolCallPart):
                    rows.append({"kind": "tool_call", "tool": p.tool_name, "detail": json.dumps(p.args_as_dict())})
                elif isinstance(p, TextPart):
                    rows.append({"kind": "answer", "tool": "", "detail": p.content[:100]})
        elif isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, ToolReturnPart):
                    rows.append({"kind": "tool_result", "tool": p.tool_name,
                                 "detail": p.model_response_str()[:100]})
    return rows

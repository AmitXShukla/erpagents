"""The agent loop.

An agent is a loop around a model:

1. Send the conversation and the tool list to the model.
2. If the model asks for tools, run them, add the results to the
   conversation, and go back to step 1.
3. If the model answers in plain text, stop. That text is the answer.

We stop after `max_steps` model calls even if the model keeps asking for
tools, so a confused model can never loop forever.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .llm import ChatModel
from .tools import Tool, ToolBox, as_text

DEFAULT_SYSTEM = (
    "You are a careful finance assistant for Pinecrest Outfitters, an online outdoor gear store. "
    "Use the tools to look up facts. Never guess a number: if no tool gives it, say you do not know. "
    "Answer in short, plain sentences and give amounts in US dollars."
)


@dataclass
class Step:
    """One thing that happened in a run."""
    n: int
    kind: str                 # "tool_call" or "answer"
    tool: str = ""
    arguments: dict = field(default_factory=dict)
    result: object = None
    seconds: float = 0.0


@dataclass
class AgentResult:
    question: str
    answer: str
    steps: list[Step]
    messages: list[dict]
    model: str
    usage: dict
    stopped: str              # "answered" or "max_steps"
    run_id: str = ""

    @property
    def tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.kind == "tool_call"]

    def show(self, width: int = 100) -> None:
        """Print the run like a transcript."""
        print(f"[question] {self.question}")
        for s in self.steps:
            if s.kind == "tool_call":
                args = ", ".join(f"{k}={v!r}" for k, v in s.arguments.items())
                print(f"[tool call] {s.tool}({args})")
                text = as_text(s.result)
                print(f"[tool result] {text[:width] + ' ...' if len(text) > width else text}")
        print(f"[answer] {self.answer}")


class Agent:
    """A model, a set of tools, a system prompt and a loop."""

    def __init__(self, model: ChatModel, tools: ToolBox | list = (), system: str = DEFAULT_SYSTEM,
                 max_steps: int = 6, name: str = "assistant", log=None, user: str = ""):
        self.model = model
        self.tools = tools if isinstance(tools, ToolBox) else ToolBox(tools)
        self.system = system
        self.max_steps = max_steps
        self.name = name
        self.log = log            # an ActionLog, or None
        self.user = user          # the person the agent works for

    def run(self, question: str, history: list[dict] | None = None) -> AgentResult:
        messages = [{"role": "system", "content": self.system}] if self.system else []
        messages += list(history or [])
        messages.append({"role": "user", "content": question})
        steps: list[Step] = []
        usage = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0}
        run_id = self.log.start_run(self.name, self.user, question) if self.log else ""
        schemas = self.tools.schemas() or None

        for _ in range(self.max_steps):
            reply = self.model.chat(messages, schemas)
            usage["model_calls"] += 1
            for k in ("input_tokens", "output_tokens"):
                usage[k] += reply.usage.get(k, 0)
            messages.append(reply.as_message())
            if not reply.tool_calls:
                steps.append(Step(len(steps) + 1, "answer", result=reply.content))
                if self.log:
                    self.log.record(run_id, self.name, "answer", result=reply.content)
                return AgentResult(question, reply.content, steps, messages, self.model.name,
                                   usage, "answered", run_id)
            for call in reply.tool_calls:
                t0 = time.perf_counter()
                result = self.tools.call(call.name, call.arguments)
                secs = time.perf_counter() - t0
                steps.append(Step(len(steps) + 1, "tool_call", call.name, call.arguments, result, secs))
                if self.log:
                    self.log.record(run_id, self.name, "tool_call", tool=call.name,
                                    arguments=call.arguments, result=result)
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                 "content": as_text(result)})

        answer = "I stopped because I reached my step limit before I had an answer."
        steps.append(Step(len(steps) + 1, "answer", result=answer))
        if self.log:
            self.log.record(run_id, self.name, "answer", result=answer, status="max_steps")
        return AgentResult(question, answer, steps, messages, self.model.name, usage, "max_steps", run_id)

    def ask(self, question: str) -> str:
        """Run and return only the answer text."""
        return self.run(question).answer

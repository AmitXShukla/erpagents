"""Local models and hosted models (chapter 28).

A local model (Ollama on your own computer or server) keeps the data in
the building and costs no fee per token, but needs a capable machine and is
usually less capable than the largest hosted models. A hosted model is a
web request away, strong and fast to start with, but the data leaves the
building and every token has a price.

You do not have to pick one for everything:

- RouterModel sends each request to a model chosen by rules, for example
  "anything with bank or salary details stays local".
- FallbackModel tries a list of models in order and uses the first that
  answers, so an outage of one service does not stop the agents.
- OfflineModel stands in for a model that cannot be reached, to test the
  fallback without a network.
- request_bodies shows what the same request looks like for each provider.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .llm import AnthropicModel, OllamaModel, OpenAICompatibleModel, Reply

SENSITIVE_RE = re.compile(
    r"bank account|routing|remit|salary|salaries|payroll|password|social security|"
    r"\b\d{6,17}\b|\*{4}\d{4}", re.I)


def last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            return str(m.get("content", ""))
    return ""


def all_text(messages: list[dict]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def is_sensitive(messages: list[dict], tools: list[dict] | None = None) -> bool:
    """True when the conversation mentions bank details, pay or long account-like numbers."""
    return bool(SENSITIVE_RE.search(all_text(messages)))


@dataclass
class Route:
    name: str
    when: Callable[[list[dict], list[dict] | None], bool]
    model: object


class RouterModel:
    """Picks a model for each request: the first route whose rule matches, else the default."""

    def __init__(self, routes: list[Route], default, name: str = "router"):
        self.routes = routes
        self.default = default
        self.name = name
        self.decisions: list[dict] = []

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        chosen, why = self.default, "default"
        for r in self.routes:
            if r.when(messages, tools):
                chosen, why = r.model, r.name
                break
        self.decisions.append({"question": last_user_text(messages)[:80], "route": why, "model": chosen.name})
        return chosen.chat(messages, tools)

    def decisions_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.decisions, columns=["question", "route", "model"])


class OfflineModel:
    """A model that cannot be reached: every call raises ConnectionError (for tests)."""

    def __init__(self, name: str = "hosted (offline)"):
        self.name = name

    def chat(self, messages, tools=None) -> Reply:
        raise ConnectionError(f"{self.name}: could not connect")


@dataclass
class FallbackModel:
    """Tries each model in order and returns the first reply. Remembers what failed."""
    models: list
    name: str = "fallback"
    failures: list[dict] = field(default_factory=list)
    used: list[str] = field(default_factory=list)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        last_error = None
        for m in self.models:
            try:
                reply = m.chat(messages, tools)
                self.used.append(m.name)
                return reply
            except Exception as e:          # connection errors, timeouts, rate limits ...
                last_error = e
                self.failures.append({"model": m.name, "error": f"{type(e).__name__}: {e}"})
        raise RuntimeError(f"No model answered. Last error: {last_error}")


def request_bodies(messages: list[dict], tools: list[dict] | None,
                   local: str = "qwen3", openai_model: str = "<model>", anthropic_model: str = "<model>") -> dict:
    """The JSON each provider client would send for the same request (nothing is sent)."""
    return {
        "ollama (local)": OllamaModel(local).request_body(messages, tools),
        "openai-compatible": OpenAICompatibleModel(openai_model).request_body(messages, tools),
        "anthropic": AnthropicModel(anthropic_model).request_body(messages, tools),
    }


# What to weigh when choosing; filled in by the reader for their own case.
CHOICE_FACTORS = pd.DataFrame([
    {"factor": "where the data goes", "local": "stays on your machine", "hosted": "sent to the provider"},
    {"factor": "cost", "local": "hardware and electricity", "hosted": "a price per token"},
    {"factor": "quality on hard questions", "local": "depends on the model size you can run",
     "hosted": "usually the strongest models"},
    {"factor": "speed", "local": "depends on your hardware", "hosted": "fast, plus network time"},
    {"factor": "setup", "local": "install and keep a model server running", "hosted": "an API key"},
    {"factor": "outages", "local": "your own machine", "hosted": "the provider's service"},
])

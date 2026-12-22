"""Talking to a language model.

Every model in this book, local or hosted, looks the same to our code:
it has a `chat(messages, tools)` method that returns a `Reply`. A reply
holds either text (the answer) or tool calls (the model asks us to run
a function), or both.

Messages use one simple format in the whole book:

    {"role": "system",    "content": "You are ..."}
    {"role": "user",      "content": "What is our cash balance?"}
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "cash_balance",
                                                         "arguments": {"as_of": "2026-01-31"}}]}
    {"role": "tool",      "tool_call_id": "c1", "name": "cash_balance", "content": "{...json...}"}

Each provider class turns this format into the format its own API
expects, and turns the API's answer back into a `Reply`.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Protocol

import httpx


@dataclass
class ToolCall:
    """The model asks us to run one tool with these arguments."""
    id: str
    name: str
    arguments: dict

    def as_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class Reply:
    """What a model sends back for one request."""
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})

    def as_message(self) -> dict:
        """The reply as an assistant message, ready to append to the conversation."""
        msg = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [c.as_dict() for c in self.tool_calls]
        return msg

    def to_dict(self) -> dict:
        return {"content": self.content, "tool_calls": [c.as_dict() for c in self.tool_calls],
                "model": self.model, "usage": dict(self.usage)}

    @classmethod
    def from_dict(cls, d: dict) -> "Reply":
        return cls(d.get("content", ""), [ToolCall(**c) for c in d.get("tool_calls", [])],
                   d.get("model", ""), dict(d.get("usage", {})))


class ChatModel(Protocol):
    """Anything with a name and a chat() method can drive our agents."""
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply: ...


def estimate_tokens(text: str) -> int:
    """A rough token count: about four characters per token in English."""
    return max(1, len(text) // 4) if text else 0


def _new_id() -> str:
    return "call_" + uuid.uuid4().hex[:8]


# --------------------------------------------------------------------------- Ollama (local)
class OllamaModel:
    """A model running on your own computer with Ollama (https://ollama.com).

    Start it with `ollama serve` and download a model that can call tools,
    for example `ollama pull qwen3`. Nothing leaves your machine.
    """

    def __init__(self, model: str = "qwen3", host: str | None = None, temperature: float = 0.0,
                 timeout: float = 300.0, transport: httpx.BaseTransport | None = None):
        self.model = model
        self.name = f"ollama:{model}"
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.temperature = temperature
        self.client = httpx.Client(timeout=timeout, transport=transport)

    @staticmethod
    def to_ollama_messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content", ""),
                            "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                           for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
            else:
                out.append({"role": m["role"], "content": m.get("content", "")})
        return out

    def request_body(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {"model": self.model, "messages": self.to_ollama_messages(messages), "stream": False,
                "options": {"temperature": self.temperature}}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        r = self.client.post(f"{self.host}/api/chat", json=self.request_body(messages, tools))
        r.raise_for_status()
        data = r.json()
        msg = data.get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append(ToolCall(_new_id(), c["function"]["name"], args))
        return Reply(msg.get("content", "") or "", calls, self.name,
                     {"input_tokens": data.get("prompt_eval_count", 0),
                      "output_tokens": data.get("eval_count", 0)})


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatibleModel:
    """Any server that speaks the OpenAI chat completions format.

    Many hosted services and local servers (vLLM, LM Studio, llama.cpp,
    Ollama's /v1 endpoint) use this format, so one class covers them all.
    """

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", temperature: float = 0.0,
                 timeout: float = 120.0, transport: httpx.BaseTransport | None = None):
        self.model = model
        self.name = f"openai:{model}"
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.temperature = temperature
        self.client = httpx.Client(timeout=timeout, transport=transport)

    @staticmethod
    def to_openai_messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or None,
                            "tool_calls": [{"id": c["id"], "type": "function",
                                            "function": {"name": c["name"],
                                                         "arguments": json.dumps(c["arguments"])}}
                                           for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m.get("content", "")})
        return out

    def request_body(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {"model": self.model, "messages": self.to_openai_messages(messages),
                "temperature": self.temperature}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = self.client.post(f"{self.base_url}/chat/completions", headers=headers,
                             json=self.request_body(messages, tools))
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = [ToolCall(c.get("id") or _new_id(), c["function"]["name"],
                          json.loads(c["function"].get("arguments") or "{}"))
                 for c in msg.get("tool_calls") or []]
        usage = data.get("usage", {})
        return Reply(msg.get("content") or "", calls, self.name,
                     {"input_tokens": usage.get("prompt_tokens", 0),
                      "output_tokens": usage.get("completion_tokens", 0)})


# --------------------------------------------------------------------------- Anthropic
class AnthropicModel:
    """A hosted model through the Anthropic Messages API.

    The API keeps the system prompt apart from the messages, and tool calls
    and tool results travel as content blocks, so we convert both ways.
    """

    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY",
                 base_url: str = "https://api.anthropic.com", max_tokens: int = 1024,
                 temperature: float = 0.0, timeout: float = 120.0,
                 transport: httpx.BaseTransport | None = None):
        self.model = model
        self.name = f"anthropic:{model}"
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = httpx.Client(timeout=timeout, transport=transport)

    @staticmethod
    def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
        system, out = "", []
        for m in messages:
            if m["role"] == "system":
                system += m["content"]
            elif m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]}
                           for c in m.get("tool_calls", [])]
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                # several tool results in a row go back in one user message
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                        and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return system, out

    def request_body(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        system, msgs = self.to_anthropic(messages)
        body = {"model": self.model, "max_tokens": self.max_tokens, "messages": msgs,
                "temperature": self.temperature}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"],
                              "input_schema": t["parameters"]} for t in tools]
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        r = self.client.post(f"{self.base_url}/v1/messages", headers=headers,
                             json=self.request_body(messages, tools))
        r.raise_for_status()
        data = r.json()
        text = "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")
        calls = [ToolCall(b["id"], b["name"], b.get("input") or {})
                 for b in data["content"] if b["type"] == "tool_use"]
        usage = data.get("usage", {})
        return Reply(text, calls, self.name, {"input_tokens": usage.get("input_tokens", 0),
                                              "output_tokens": usage.get("output_tokens", 0)})


# --------------------------------------------------------------------------- choosing a model
DEFAULT_MODEL = "stand-in"


def make_model(spec: str) -> ChatModel:
    """Build a model from a short text like "ollama:qwen3".

    - "stand-in"                      the rule-based stand-in (no network, no key)
    - "ollama:<model>"                a local model in Ollama
    - "openai:<model>"                OpenAI's API (key in OPENAI_API_KEY)
    - "openai:<model>@<base_url>"     any OpenAI-compatible server
    - "anthropic:<model>"             Anthropic's API (key in ANTHROPIC_API_KEY)
    """
    from .standin import StandInModel

    spec = spec.strip()
    if spec in ("", "stand-in", "standin"):
        return StandInModel()
    provider, _, rest = spec.partition(":")
    if provider == "ollama":
        return OllamaModel(rest or "qwen3")
    if provider == "openai":
        model, _, base = rest.partition("@")
        return OpenAICompatibleModel(model, base_url=base or "https://api.openai.com/v1")
    if provider == "anthropic":
        return AnthropicModel(rest)
    raise ValueError(f"Unknown model spec {spec!r}. Try 'stand-in' or 'ollama:qwen3'.")


def get_model(spec: str | None = None, cassette: str | None = None) -> ChatModel:
    """The model the chapters use.

    It reads the environment variable ERP_AGENT_MODEL (default "stand-in").
    With `cassette="ch02"` it also uses the recordings in cassettes/ch02.json:
    - with a real model and ERP_AGENT_RECORD=1, every reply is saved there;
    - with the stand-in, a saved reply is played back when the same request
      comes again, so the book can show a real model's answers without a key.
    """
    from .cassette import RecordingModel, ReplayModel, cassette_path

    spec = spec if spec is not None else os.environ.get("ERP_AGENT_MODEL", DEFAULT_MODEL)
    model = make_model(spec)
    if cassette is None:
        return model
    path = cassette_path(cassette)
    if model.name == "stand-in":
        return ReplayModel(path, fallback=model) if path.exists() else model
    if os.environ.get("ERP_AGENT_RECORD") == "1":
        return RecordingModel(model, path)
    return model

"""Record a real model's replies once, play them back later.

A book is built again and again (on your laptop, on GitHub Actions), but
a language model costs money, needs a key or a big computer, and gives a
slightly different answer each time. So we record.

- RecordingModel wraps a real model and saves every reply in a JSON file,
  keyed by a fingerprint of the request (the messages and the tool list).
- ReplayModel looks a request up in that file. If it finds it, it returns
  the saved reply. If not, it asks the fallback model (the stand-in).

Tool results come from our sample company, which is the same every time,
so the same question leads to the same requests and the same fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .llm import ChatModel, Reply


def cassette_path(name: str) -> Path:
    """cassettes/<name>.json next to the chapter (or in ERP_AGENT_CASSETTES)."""
    folder = Path(os.environ.get("ERP_AGENT_CASSETTES", "cassettes"))
    return folder / f"{name}.json"


def fingerprint(messages: list[dict], tools: list[dict] | None) -> str:
    """A short, stable id for one request. Tool call ids are left out,
    because each model invents its own."""
    clean = []
    for m in messages:
        m = {k: v for k, v in m.items() if k != "tool_call_id"}
        if "tool_calls" in m:
            m["tool_calls"] = [{"name": c["name"], "arguments": c["arguments"]} for c in m["tool_calls"]]
        clean.append(m)
    blob = json.dumps({"messages": clean, "tools": [t["name"] for t in tools or []]},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class RecordingModel:
    """Pass every request to a real model and save its reply."""

    def __init__(self, inner: ChatModel, path: Path):
        self.inner, self.path = inner, Path(path)
        self.name = inner.name
        self.saved = 0

    def chat(self, messages, tools=None) -> Reply:
        reply = self.inner.chat(messages, tools)
        data = _load(self.path)
        data[fingerprint(messages, tools)] = reply.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        self.saved += 1
        return reply


class ReplayModel:
    """Play saved replies back; ask the fallback model for anything new."""

    def __init__(self, path: Path, fallback: ChatModel):
        self.path, self.fallback = Path(path), fallback
        self.data = _load(self.path)
        self.hits = self.misses = 0
        recorded = {d.get("model", "") for d in self.data.values()} - {""}
        self.name = f"replay of {', '.join(sorted(recorded)) or 'nothing'}"

    def chat(self, messages, tools=None) -> Reply:
        key = fingerprint(messages, tools)
        if key in self.data:
            self.hits += 1
            return Reply.from_dict(self.data[key])
        self.misses += 1
        return self.fallback.chat(messages, tools)

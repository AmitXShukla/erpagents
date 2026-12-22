"""Cost, speed and caching (chapter 27).

Every model call costs money (hosted) or computer time (local), and every
call takes time. Three levers:

1. Fewer tokens: shorter prompts, fewer tools in the list, smaller results.
2. Fewer calls: answer from a cache when the same request comes again.
3. Cheaper calls: a smaller model for easy questions (chapter 28).

- PriceTable: prices per million tokens that YOU fill in from your
  provider's price page. The EXAMPLE_PRICES below are made-up round numbers
  for practice, not any provider's real prices.
- cost_of(usage, price): what one run cost.
- estimate_seconds(usage, ...): a rough time from token counts and speeds.
- CachedModel: answers a repeated request from a cache (no model call).
- CachedToolBox: keeps read-only tool results for a while (a time to live).
- measure(agent, questions): calls, tokens and seconds for each question.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from .cassette import fingerprint
from .llm import Reply
from .tools import ToolBox


@dataclass(frozen=True)
class Price:
    """Dollars per one million tokens."""
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float | None = None   # some providers charge less for a cached prompt prefix


# Made-up example prices for practice. Look up real prices before you plan a budget.
EXAMPLE_PRICES: dict[str, Price] = {
    "small-hosted (example)": Price(0.25, 1.25, 0.03),
    "large-hosted (example)": Price(3.00, 15.00, 0.30),
    "local (electricity only)": Price(0.0, 0.0, 0.0),
}


def cost_of(usage: dict, price: Price, cached_input_tokens: int = 0) -> float:
    """Dollars for one run's usage {input_tokens, output_tokens}."""
    inp = usage.get("input_tokens", 0) - cached_input_tokens
    out = usage.get("output_tokens", 0)
    cached_rate = price.cached_input_per_m if price.cached_input_per_m is not None else price.input_per_m
    return (inp * price.input_per_m + cached_input_tokens * cached_rate + out * price.output_per_m) / 1_000_000


def estimate_seconds(usage: dict, input_tokens_per_s: float = 2000, output_tokens_per_s: float = 40,
                     seconds_per_call: float = 0.3) -> float:
    """A rough time for a run: reading the prompt, writing the reply, and a fixed wait per call.
    The default speeds are example numbers; measure your own model (chapter 28)."""
    calls = usage.get("model_calls", 1)
    return (usage.get("input_tokens", 0) / input_tokens_per_s
            + usage.get("output_tokens", 0) / output_tokens_per_s + calls * seconds_per_call)


class CachedModel:
    """Wraps a model. The same request (same messages and tools) is answered
    from the cache the second time, with no model call and no cost."""

    def __init__(self, inner, max_items: int = 1000):
        self.inner = inner
        self.name = inner.name
        self.cache: dict[str, Reply] = {}
        self.max_items = max_items
        self.hits = 0
        self.misses = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        key = fingerprint(messages, tools)
        if key in self.cache:
            self.hits += 1
            r = self.cache[key]
            return Reply(r.content, r.tool_calls, r.model, {"input_tokens": 0, "output_tokens": 0, "cached": True})
        self.misses += 1
        reply = self.inner.chat(messages, tools)
        if len(self.cache) >= self.max_items:
            self.cache.pop(next(iter(self.cache)))       # drop the oldest entry
        self.cache[key] = reply
        return reply

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "hit_rate": round(self.hits / total, 3) if total else 0.0,
                "items": len(self.cache)}


class CachedToolBox(ToolBox):
    """Keeps results of read-only tools for ttl_seconds. Tools that write are never cached.

    clock is a function that returns seconds; pass your own to test expiry
    without waiting.
    """

    def __init__(self, tools=(), ttl_seconds: float = 300, clock: Callable[[], float] = time.monotonic):
        super().__init__(tools)
        self.ttl = ttl_seconds
        self.clock = clock
        self.store: dict[str, tuple[float, Any]] = {}
        self.hits = 0
        self.misses = 0

    def call(self, name: str, arguments: dict | None = None) -> Any:
        if name not in self.tools or self.tools[name].writes:
            return super().call(name, arguments)
        key = fingerprint([{"role": "tool", "name": name, "content": arguments or {}}], None)
        now = self.clock()
        if key in self.store and now - self.store[key][0] < self.ttl:
            self.hits += 1
            return self.store[key][1]
        self.misses += 1
        result = super().call(name, arguments)
        if not (isinstance(result, dict) and "error" in result):
            self.store[key] = (now, result)
        return result

    def clear(self) -> None:
        """Empty the cache, for example after a posting changes the numbers."""
        self.store.clear()


def measure(agent, questions: list[str], price: Price | None = None) -> pd.DataFrame:
    """Run each question once and record calls, tokens, seconds and (optionally) cost."""
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        r = agent.run(q)
        secs = time.perf_counter() - t0
        row = {"question": q, "model_calls": r.usage.get("model_calls", 0),
               "input_tokens": r.usage.get("input_tokens", 0), "output_tokens": r.usage.get("output_tokens", 0),
               "tool_calls": len(r.tool_calls), "seconds": round(secs, 4)}
        if price is not None:
            row["cost"] = round(cost_of(r.usage, price), 6)
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class Budget:
    """A spending limit for agents: stop when the month's cost would pass it."""
    monthly_limit: float
    spent: float = 0.0
    runs: list[float] = field(default_factory=list)

    def charge(self, amount: float) -> bool:
        """Add a run's cost. Returns False (and adds nothing) if it would pass the limit."""
        if self.spent + amount > self.monthly_limit:
            return False
        self.spent += amount
        self.runs.append(amount)
        return True

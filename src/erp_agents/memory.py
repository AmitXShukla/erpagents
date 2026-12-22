"""Memory: what an agent keeps between questions, and what it must forget.

- Short-term memory is the conversation: the earlier messages we send
  again with each new question. `Conversation` keeps them, and drops the
  oldest turns when the conversation grows past a token budget.
- Long-term memory is a small store of facts with their source and date
  (`MemoryStore`), saved in a database, recalled by words.
- Some things must not be remembered at all: personal data such as email
  addresses or phone numbers, and secrets such as card or bank numbers.
  `redact()` masks them before anything is stored or sent to a model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

import pandas as pd
from sqlalchemy import Column, Date, Integer, MetaData, String, Table, Text, select

from .agent import Agent, AgentResult
from .llm import estimate_tokens
from .standin import words

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
ACCOUNT_RE = re.compile(r"\b(?:account|acct|iban|routing)\s*(?:no\.?|number|#)?\s*:?\s*[\w-]{6,}\b", re.I)


def redact(text: str) -> str:
    """Mask email addresses, phone numbers, card numbers and bank account numbers."""
    text = EMAIL_RE.sub("[email removed]", text)
    text = CARD_RE.sub("[number removed]", text)
    text = ACCOUNT_RE.sub("[bank details removed]", text)
    text = PHONE_RE.sub("[phone removed]", text)
    return text


def message_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(json.dumps(m, default=str)) for m in messages)


class Conversation:
    """Several questions to one agent, with the earlier turns as context.

    A turn is one question with everything that followed it (tool calls,
    tool results, the answer). When the history is above max_tokens, the
    oldest turns are dropped first, but the most recent turn always stays.
    """

    def __init__(self, agent: Agent, max_tokens: int = 4000, redact_input: bool = True):
        self.agent = agent
        self.max_tokens = max_tokens
        self.redact_input = redact_input
        self.turns: list[list[dict]] = []
        self.dropped = 0

    @property
    def history(self) -> list[dict]:
        return [m for turn in self.turns for m in turn]

    def ask(self, question: str) -> AgentResult:
        if self.redact_input:
            question = redact(question)
        result = self.agent.run(question, history=self.history)
        new = result.messages[len(self.history) + (1 if self.agent.system else 0):]
        self.turns.append(new)
        self.trim()
        return result

    def trim(self) -> None:
        while len(self.turns) > 1 and message_tokens(self.history) > self.max_tokens:
            self.turns.pop(0)
            self.dropped += 1

    def summary(self) -> pd.DataFrame:
        rows = []
        for i, turn in enumerate(self.turns, start=1 + self.dropped):
            q = next(m["content"] for m in turn if m["role"] == "user")
            tools = [c["name"] for m in turn if m["role"] == "assistant" for c in m.get("tool_calls", [])]
            rows.append({"turn": i, "question": q, "tools": ", ".join(tools), "tokens": message_tokens(turn)})
        return pd.DataFrame(rows)


metadata = MetaData()
agent_memory = Table(
    "agent_memory", metadata,
    Column("memory_id", Integer, primary_key=True),
    Column("topic", String(80), nullable=False),
    Column("fact", Text, nullable=False),
    Column("source", String(120), nullable=False),     # where it came from: a document id, a person, a run
    Column("created", Date, nullable=False),
    Column("expires", Date),                           # facts get old: after this date, ignore it
)


@dataclass
class Fact:
    memory_id: int
    topic: str
    fact: str
    source: str
    created: date
    expires: date | None


class MemoryStore:
    """Long-term memory: facts with a source and an expiry date, kept in a database table."""

    def __init__(self, engine):
        self.engine = engine
        metadata.create_all(engine, tables=[agent_memory])

    def remember(self, topic: str, fact: str, source: str, created: date,
                 expires: date | None = None) -> int:
        """Store a fact (personal data and secrets are masked first). Every fact needs a source."""
        if not source:
            raise ValueError("A fact without a source cannot be checked later, so it is not stored.")
        with self.engine.begin() as con:
            r = con.execute(agent_memory.insert().values(topic=topic, fact=redact(fact), source=source,
                                                         created=created, expires=expires))
            return int(r.inserted_primary_key[0])

    def recall(self, query: str, on: date, k: int = 3) -> list[Fact]:
        """Facts that share words with the query and have not expired on the given date."""
        q = set(words(query))
        with self.engine.connect() as con:
            rows = con.execute(select(agent_memory)).fetchall()
        scored = []
        for r in rows:
            if r.expires is not None and r.expires < on:
                continue
            score = len(q & set(words(f"{r.topic} {r.fact}")))
            if score:
                scored.append((score, r.memory_id, Fact(*r)))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [f for _, _, f in scored[:k]]

    def forget(self, memory_id: int) -> None:
        with self.engine.begin() as con:
            con.execute(agent_memory.delete().where(agent_memory.c.memory_id == memory_id))

    def frame(self) -> pd.DataFrame:
        with self.engine.connect() as con:
            return pd.read_sql(select(agent_memory), con)

    def as_context(self, query: str, on: date, k: int = 3) -> str:
        """Recalled facts as text for the system prompt, each with its source and date."""
        facts = self.recall(query, on, k)
        if not facts:
            return ""
        lines = [f"- {f.fact} (source: {f.source}, {f.created.isoformat()})" for f in facts]
        return "Things you were told earlier (check them before you rely on them):\n" + "\n".join(lines)

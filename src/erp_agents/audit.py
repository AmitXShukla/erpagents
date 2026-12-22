"""Who did what, and who said yes.

Two records keep agents honest:

- ActionLog: every question, tool call and answer, one row each
  (the agent_action table).
- ApprovalQueue: things an agent wants to change, such as a journal
  entry, wait here as proposals until a person approves or rejects them
  (the agent_proposal table). Only an approved proposal is carried out.

An agent never posts to the ledger by itself. It proposes; a person
approves; then our own code posts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable

import pandas as pd
from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, Text, create_engine

from .tools import to_jsonable

metadata = MetaData()

agent_action = Table(
    "agent_action", metadata,
    Column("action_id", Integer, primary_key=True),
    Column("run_id", String(20), nullable=False),
    Column("ts", DateTime, nullable=False),
    Column("agent", String(40), nullable=False),
    Column("user_name", String(40)),
    Column("kind", String(20), nullable=False),     # question, tool_call, answer, proposal, decision
    Column("tool", String(60)),
    Column("arguments", Text),                      # JSON
    Column("result", Text),                         # JSON, cut to 2,000 characters
    Column("status", String(20)),
)

agent_proposal = Table(
    "agent_proposal", metadata,
    Column("proposal_id", String(20), primary_key=True),
    Column("run_id", String(20)),
    Column("agent", String(40), nullable=False),
    Column("kind", String(30), nullable=False),     # journal_entry, purchase_order, email, ...
    Column("summary", Text, nullable=False),
    Column("payload", Text, nullable=False),        # JSON: everything needed to carry it out
    Column("amount", String(20)),
    Column("status", String(20), nullable=False),   # proposed, approved, rejected, done, failed
    Column("created_at", DateTime, nullable=False),
    Column("decided_by", String(40)),
    Column("decided_at", DateTime),
    Column("note", Text),
    Column("result", Text),                         # for example the journal entry id
)


def _json(value: Any, limit: int = 2000) -> str:
    text = json.dumps(to_jsonable(value), default=str)
    return text if len(text) <= limit else text[:limit] + "...(cut)"


class ActionLog:
    """Keeps one row for every step every agent takes."""

    def __init__(self, clock: Callable[[], datetime] = datetime.now):
        self.rows: list[dict] = []
        self.clock = clock
        self._runs = 0

    @property
    def current_run(self) -> str:
        """The run id of the most recent agent run (handy inside a proposing tool)."""
        return self.rows[-1]["run_id"] if self.rows else ""

    def start_run(self, agent: str, user: str, question: str) -> str:
        self._runs += 1
        run_id = f"RUN-{self._runs:04d}"
        self.record(run_id, agent, "question", result=question, user=user)
        return run_id

    def record(self, run_id: str, agent: str, kind: str, tool: str = "", arguments=None,
               result=None, status: str = "ok", user: str = "") -> dict:
        row = {"action_id": len(self.rows) + 1, "run_id": run_id, "ts": self.clock(), "agent": agent,
               "user_name": user, "kind": kind, "tool": tool,
               "arguments": _json(arguments) if arguments is not None else "",
               "result": _json(result) if result is not None else "", "status": status}
        self.rows.append(row)
        return row

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=[c.name for c in agent_action.columns])

    def save(self, engine) -> int:
        """Write the rows to the agent_action table (created if missing)."""
        metadata.create_all(engine, tables=[agent_action, agent_proposal])
        with engine.begin() as con:
            con.execute(agent_action.delete())
            if self.rows:
                con.execute(agent_action.insert(), self.rows)
        return len(self.rows)


@dataclass
class Proposal:
    proposal_id: str
    agent: str
    kind: str
    summary: str
    payload: dict
    amount: float | None = None
    run_id: str = ""
    status: str = "proposed"
    created_at: datetime = field(default_factory=datetime.now)
    decided_by: str = ""
    decided_at: datetime | None = None
    note: str = ""
    result: Any = None


class ApprovalQueue:
    """Proposals wait here. A handler for each kind carries out approved ones."""

    def __init__(self, log: ActionLog | None = None, clock: Callable[[], datetime] = datetime.now,
                 policy: Callable[[Proposal, str], None] | None = None, log_refusals: bool = False):
        self.proposals: dict[str, Proposal] = {}
        self.log_refusals = log_refusals   # True: a refused approval leaves a "refused" row in the log
        self.handlers: dict[str, Callable[[dict], Any]] = {}
        self.log = log
        self.clock = clock
        self.policy = policy      # raises PermissionError when the approver may not approve this proposal

    def register(self, kind: str, handler: Callable[[dict], Any]) -> None:
        """Say how to carry out an approved proposal of one kind."""
        self.handlers[kind] = handler

    def propose(self, agent: str, kind: str, summary: str, payload: dict,
                amount: float | None = None, run_id: str = "") -> Proposal:
        if kind not in self.handlers:
            raise ValueError(f"No handler for proposals of kind {kind!r}.")
        pid = f"PRP-{len(self.proposals) + 1:04d}"
        p = Proposal(pid, agent, kind, summary, to_jsonable(payload), amount, run_id,
                     created_at=self.clock())
        self.proposals[pid] = p
        if self.log:
            self.log.record(run_id or "-", agent, "proposal", tool=kind, arguments=payload,
                            result=summary, status="proposed")
        return p

    def pending(self) -> list[Proposal]:
        return [p for p in self.proposals.values() if p.status == "proposed"]

    def approve(self, proposal_id: str, approver: str, note: str = "") -> Proposal:
        p = self.proposals[proposal_id]
        if p.status != "proposed":
            raise ValueError(f"{proposal_id} is already {p.status}.")
        if approver == p.agent:
            raise PermissionError("An agent cannot approve its own proposal.")
        if self.policy is not None:
            try:
                self.policy(p, approver)
            except PermissionError as e:
                if self.log and self.log_refusals:
                    self.log.record(p.run_id or "-", approver, "decision", tool=p.kind,
                                    arguments={"proposal_id": proposal_id}, result=str(e), status="refused",
                                    user=approver)
                raise
        p.status, p.decided_by, p.decided_at, p.note = "approved", approver, self.clock(), note
        try:
            # the handler gets the payload plus who approved it, so the ERP records a person, not the agent
            p.result = to_jsonable(self.handlers[p.kind]({**p.payload, "approved_by": approver}))
            p.status = "done"
        except Exception as e:
            p.status, p.result = "failed", f"{type(e).__name__}: {e}"
        if self.log:
            self.log.record(p.run_id or "-", approver, "decision", tool=p.kind,
                            arguments={"proposal_id": proposal_id}, result=p.result, status=p.status,
                            user=approver)
        return p

    def reject(self, proposal_id: str, approver: str, note: str = "") -> Proposal:
        p = self.proposals[proposal_id]
        if p.status != "proposed":
            raise ValueError(f"{proposal_id} is already {p.status}.")
        p.status, p.decided_by, p.decided_at, p.note = "rejected", approver, self.clock(), note
        if self.log:
            self.log.record(p.run_id or "-", approver, "decision", tool=p.kind,
                            arguments={"proposal_id": proposal_id}, result=note, status="rejected",
                            user=approver)
        return p

    def save(self, engine) -> int:
        """Write the proposals to the agent_proposal table (created if missing)."""
        metadata.create_all(engine, tables=[agent_action, agent_proposal])
        rows = self.frame().astype(object).where(lambda f: f.notna(), None).to_dict("records")
        for r in rows:
            r["amount"] = None if r["amount"] is None else str(r["amount"])
        with engine.begin() as con:
            con.execute(agent_proposal.delete())
            if rows:
                con.execute(agent_proposal.insert(), rows)
        return len(rows)

    def frame(self) -> pd.DataFrame:
        rows = []
        for p in self.proposals.values():
            d = asdict(p)
            d["payload"] = _json(d["payload"])
            d["result"] = _json(d["result"]) if d["result"] is not None else ""
            rows.append(d)
        return pd.DataFrame(rows, columns=[c.name for c in agent_proposal.columns])


# ---------------------------------------------------------------------- tamper evidence (chapter 22)
SEAL_FIELDS = ["action_id", "run_id", "ts", "agent", "user_name", "kind", "tool", "arguments", "result", "status"]


def row_hash(row: dict, prev_hash: str) -> str:
    """SHA-256 of one log row together with the hash of the row before it."""
    body = json.dumps({k: str(row.get(k, "")) for k in SEAL_FIELDS}, sort_keys=True)
    return hashlib.sha256((prev_hash + body).encode("utf-8")).hexdigest()


def seal(frame: pd.DataFrame) -> pd.DataFrame:
    """Add prev_hash and hash columns that chain every row to the one before.

    Change one old row, and its hash and every hash after it stop matching.
    """
    out = frame.copy()
    prev, hashes, prevs = "0" * 64, [], []
    for row in out.to_dict("records"):
        prevs.append(prev)
        prev = row_hash(row, prev)
        hashes.append(prev)
    out["prev_hash"], out["hash"] = prevs, hashes
    return out


def verify_seal(frame: pd.DataFrame) -> list:
    """The action_ids of rows whose hash does not match. An empty list means intact."""
    prev, broken = "0" * 64, []
    for row in frame.to_dict("records"):
        if row["prev_hash"] != prev or row_hash(row, prev) != row["hash"]:
            broken.append(row["action_id"])
        prev = row["hash"]
    return broken


def trace(log: ActionLog, queue: "ApprovalQueue", result_value) -> pd.DataFrame:
    """Everything behind one change: find the proposal whose result is
    result_value (for example a journal entry id or a voucher id), then list
    the run that proposed it and the decision, in time order."""
    import re
    pattern = re.compile(r"(?<![\w-])" + re.escape(str(result_value)) + r"(?![\w-])")
    found = [p for p in queue.proposals.values()
             if p.result is not None and pattern.search(json.dumps(to_jsonable(p.result), default=str))]
    if not found:
        return pd.DataFrame(columns=["action_id", "run_id", "ts", "agent", "user_name", "kind", "tool",
                                     "arguments", "result", "status"])
    frame = log.frame()
    keep = set()
    for p in found:
        if p.run_id:
            keep |= set(frame.index[frame["run_id"] == p.run_id])
        keep |= set(frame.index[frame["arguments"].str.contains(f'"{p.proposal_id}"', regex=False)])
    return frame.loc[sorted(keep)].reset_index(drop=True)


def memory_engine():
    """An in-memory SQLite database, handy for examples."""
    return create_engine("sqlite://")

"""Monitoring agents in production (chapter 29).

Tests (chapters 25 and 26) tell you an agent worked on the questions you
thought of. Monitoring tells you how it works on the questions people
really ask, every day. Everything we need is already in the action log
(chapter 22): one row per question, tool call, answer, proposal and
decision, with times.

- SimClock: a clock you move forward by hand, so a simulated week is the
  same on every build.
- simulate_week: a week of Pinecrest staff asking the finance agent
  questions and approving proposals, written into an ActionLog.
- run_table: one row per agent run (questions, tool calls, errors, how it
  stopped, seconds).
- daily_metrics: the numbers to watch each day.
- check_alerts: rules such as "tool error rate above 10 percent".
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from .agent import Agent
from .audit import ActionLog


class SimClock:
    """A clock for simulations: now() returns the current time; advance() moves it."""

    def __init__(self, start: datetime):
        self.t = start

    def __call__(self) -> datetime:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)


class TimedModel:
    """Wraps a model and moves a SimClock forward for each call, as a real model's
    wait would. seconds_per_call is drawn around a mean, from a fixed random seed."""

    def __init__(self, inner, clock: SimClock, mean_seconds: float = 1.8, rng: random.Random | None = None):
        self.inner, self.clock, self.mean = inner, clock, mean_seconds
        self.name = inner.name
        self.rng = rng or random.Random(0)
        self.slow_until: datetime | None = None     # simulate a slow provider for a while

    def chat(self, messages, tools=None):
        secs = max(0.2, self.rng.gauss(self.mean, self.mean * 0.3))
        if self.slow_until and self.clock() < self.slow_until:
            secs *= 4
        self.clock.advance(secs)
        return self.inner.chat(messages, tools)


# What people ask in a normal week: (who, question). Some are worded in ways the
# agent handles badly, as real questions often are.
WEEK_QUESTIONS = [
    ("Dana Brooks", "What was the cash balance on {d}?"),
    ("Dana Brooks", "Show budget vs actual for 2026-01."),
    ("Dana Brooks", "Show the trial balance on {d}."),
    ("Luis Ortega", "Which supplier invoices failed the match?"),
    ("Luis Ortega", "List the supplier invoices for SUP-0007."),
    ("Luis Ortega", "What do we owe suppliers on {d}?"),
    ("Priya Raman", "Show the receivables aging on {d}."),
    ("Priya Raman", "What is the customer balance for CUS-W006 on {d}?"),
    ("Sam Whitfield", "What is the stock on hand of HAT-5003?"),
    ("Sam Whitfield", "Show the open purchase orders for SUP-0003."),
    ("Grace Kim", "Show the income statement from 2026-01-01 to {d}."),
    ("Grace Kim", "How much cash did we have at the end of January?"),
    ("Sam Whitfield", "Any late deliveries this week?"),
    ("Priya Raman", "Who still owes us from December?"),
]


def simulate_week(make_agent, start: date = date(2026, 2, 2), days: int = 5, runs_per_day: int = 24,
                  seed: int = 29, bad_day: int | None = 3, log: ActionLog | None = None) -> ActionLog:
    """Simulate staff using the agent for a working week.

    make_agent(model, log, user) must return an Agent. On bad_day (index from
    0) the model provider is slow for three hours and a new kind of question
    ("Any late deliveries this week?") is asked more often, so the metrics
    have something to show.
    """
    rng = random.Random(seed)
    clock = SimClock(datetime.combine(start, datetime.min.time()))
    log = log or ActionLog(clock=clock)
    log.clock = clock
    from .standin import StandInModel
    timed = TimedModel(StandInModel(), clock, rng=random.Random(seed + 1))
    for day in range(days):
        d = start + timedelta(days=day)
        clock.t = datetime.combine(d, datetime.min.time()) + timedelta(hours=8)
        if day == bad_day:
            timed.slow_until = clock.t + timedelta(hours=3)
        for _ in range(runs_per_day):
            clock.advance(rng.uniform(300, 1500))            # people ask every 5 to 25 minutes
            weights = [1.0] * (len(WEEK_QUESTIONS) - 3) + [0.3, 0.3, 0.3]   # oddly worded ones are rarer
            if day == bad_day:
                weights[-2] = 8.0                             # a new question type shows up
            user, q = rng.choices(WEEK_QUESTIONS, weights=weights)[0]
            q = q.format(d=(d - timedelta(days=1)).isoformat())
            agent: Agent = make_agent(timed, log, user)
            agent.run(q)
    return log


def run_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per agent run from an action log frame."""
    rows = []
    for run_id, g in frame.groupby("run_id", sort=False):
        q = g[g["kind"] == "question"]
        if q.empty:
            continue
        calls = g[g["kind"] == "tool_call"]
        errors = calls["result"].fillna("").str.contains('"error"', regex=False).sum()
        answer = g[g["kind"] == "answer"]
        ans_text = answer["result"].iloc[-1] if len(answer) else ""
        start, end = g["ts"].min(), g["ts"].max()
        rows.append({
            "run_id": run_id, "day": pd.Timestamp(start).date(), "start": start, "agent": q["agent"].iloc[0],
            "user": q["user_name"].iloc[0], "question": str(q["result"].iloc[0]).strip('"'),
            "tool_calls": len(calls), "tool_errors": int(errors),
            "no_tool": len(calls) == 0,
            "stopped": "max_steps" if (len(answer) and answer["status"].iloc[-1] == "max_steps") else "answered",
            "could_not_match": "could not match" in ans_text,
            "seconds": (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds(),
        })
    return pd.DataFrame(rows)


def daily_metrics(runs: pd.DataFrame) -> pd.DataFrame:
    """The numbers to watch, one row per day."""
    g = runs.groupby("day")
    out = pd.DataFrame({
        "runs": g.size(),
        "users": g["user"].nunique(),
        "tool_calls": g["tool_calls"].sum(),
        "tool_error_rate": (g["tool_errors"].sum() / g["tool_calls"].sum().clip(lower=1)).round(3),
        "unanswered_rate": g["could_not_match"].mean().round(3),
        "step_limit_rate": (g["stopped"].apply(lambda s: (s == "max_steps").mean())).round(3),
        "p50_seconds": g["seconds"].median().round(2),
        "p95_seconds": g["seconds"].quantile(0.95).round(2),
    })
    return out.reset_index()


@dataclass
class AlertRule:
    metric: str
    above: float
    message: str


DEFAULT_RULES = [
    AlertRule("unanswered_rate", 0.10, "More than 10% of questions matched no tool: look for a new kind of question."),
    AlertRule("tool_error_rate", 0.05, "More than 5% of tool calls failed: check the tools and the ERP."),
    AlertRule("step_limit_rate", 0.02, "Runs are hitting the step limit: look for loops."),
    AlertRule("p95_seconds", 12.0, "Slow answers: the slowest 5% took more than 12 seconds."),
]


def check_alerts(daily: pd.DataFrame, rules: list[AlertRule] = DEFAULT_RULES) -> pd.DataFrame:
    rows = []
    for _, d in daily.iterrows():
        for r in rules:
            if d[r.metric] > r.above:
                rows.append({"day": d["day"], "metric": r.metric, "value": d[r.metric], "limit": r.above,
                             "message": r.message})
    return pd.DataFrame(rows, columns=["day", "metric", "value", "limit", "message"])


def top_unanswered(runs: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The questions the agent could not match, most frequent first: the work list for new tools."""
    bad = runs[runs["could_not_match"]]
    return (bad.groupby("question").size().sort_values(ascending=False).head(n)
            .rename("times").reset_index())

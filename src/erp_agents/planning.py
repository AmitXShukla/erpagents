"""Plan first, then act.

A single agent loop (chapter 2) decides one step at a time. For a longer
task, such as "get ready to pay Northfork", it helps to write the whole plan
first, show it to a person, and then carry it out step by step.

- Planner: asks a model for a plan. The model answers by calling one tool,
  submit_plan(steps), so the plan comes back as a clean list.
- Plan and PlanStep: the plan, one short task per step.
- run_plan: gives each step to an Agent, keeps every result, and stops (or
  skips the steps that need a failed one) when a step goes wrong.

The stand-in model cannot plan. It copies the example plan whose task is
closest to yours and swaps in the ids and dates, like the SQL examples of
chapter 8. A real model writes a new plan from the tools and the examples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .agent import Agent, AgentResult
from .tools import ToolBox, tool

PLANNER_SYSTEM = """You plan work for Pinecrest Outfitters' finance team.
Break the task into short steps. Each step must be one question that one of
the tools below can answer, or one proposal for a person to approve. Never
post, pay or send anything yourself. Answer by calling submit_plan once.

Tools the workers can use:
{tools}

Examples:
{examples}
"""

PLAN_EXAMPLES = """Task: Get ready to pay Northfork Down Works (SUP-0002) this week.
Plan:
1. List the supplier invoices for SUP-0002.
2. List the match exceptions for the supplier invoices.
3. Search the documents for the SUP-0002 supply agreement prices and terms.
4. Show the open purchase orders for SUP-0002.

Task: Explain why outbound shipping is over budget in 2026-01.
Plan:
1. Show budget vs actual for 2026-01.
2. Show the activity of account 6620 from 2026-01-01 to 2026-01-31.
3. List the supplier invoices for SUP-0007.
4. Search the documents for the Westline carrier agreement invoice rule.

Task: Check whether customer CUS-W006 can get more credit.
Plan:
1. Show the customer balance for CUS-W006 on 2026-01-31.
2. Show the receivables aging on 2026-01-31.
3. Search the documents for the credit and collections policy limit.
"""


@dataclass
class PlanStep:
    n: int
    task: str
    depends_on: list[int] = field(default_factory=list)   # step numbers this step needs
    status: str = "planned"       # planned, done, failed, skipped
    answer: str = ""
    tools_used: list[str] = field(default_factory=list)
    run_id: str = ""


@dataclass
class Plan:
    goal: str
    steps: list[PlanStep]
    model: str = ""

    def show(self) -> None:
        print(f"Plan for: {self.goal}")
        for s in self.steps:
            need = f"  (needs step {', '.join(map(str, s.depends_on))})" if s.depends_on else ""
            print(f"  {s.n}. {s.task}{need}")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"step": s.n, "task": s.task, "status": s.status,
                              "tools_used": ", ".join(s.tools_used), "run_id": s.run_id}
                             for s in self.steps])


NEEDS_RE = re.compile(r"\(needs step[s]? ([\d, and]+)\)", re.I)


def parse_steps(lines: list[str]) -> list[PlanStep]:
    """Turn the model's list of step texts into PlanSteps.

    A step may say "(needs step 1)" or "(needs steps 1 and 2)". Without that,
    a step needs nothing, so a failure stops only the steps that say they
    need it.
    """
    steps = []
    for i, text in enumerate(lines, 1):
        text = re.sub(r"^\s*\d+[.)]\s*", "", str(text)).strip()
        needs = []
        m = NEEDS_RE.search(text)
        if m:
            needs = [int(x) for x in re.findall(r"\d+", m[1]) if int(x) < i]
            text = NEEDS_RE.sub("", text).strip()
        if text:
            steps.append(PlanStep(len(steps) + 1, text, needs))
    return steps


class Planner:
    """Asks a model for a plan. The model must call submit_plan(steps)."""

    def __init__(self, model, tools: ToolBox | list, examples: str = PLAN_EXAMPLES, max_steps: int = 8):
        self.model = model
        self.tools = tools if isinstance(tools, ToolBox) else ToolBox(tools)
        self.examples = examples
        self.max_steps = max_steps

    def system_prompt(self) -> str:
        listing = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.tools.values())
        return PLANNER_SYSTEM.format(tools=listing, examples=self.examples.strip())

    def plan(self, goal: str) -> Plan:
        @tool
        def submit_plan(steps: list[str]) -> dict:
            """Submit the plan as a list of short steps, in order.

            Args:
                steps: one short task per step, in the order to do them
            """
            return {"steps": len(steps)}

        messages = [{"role": "system", "content": self.system_prompt()},
                    {"role": "user", "content": goal}]
        reply = self.model.chat(messages, [submit_plan.schema()])
        for call in reply.tool_calls:
            if call.name == "submit_plan":
                lines = call.arguments.get("steps") or []
                return Plan(goal, parse_steps(lines)[: self.max_steps], self.model.name)
        return Plan(goal, [], self.model.name)


def step_failed(result: AgentResult) -> str:
    """Why a step went wrong, or "" when it went fine."""
    if result.stopped != "answered":
        return "the agent reached its step limit"
    if not result.tool_calls:
        return "no tool matched the step"
    errors = [s for s in result.tool_calls if isinstance(s.result, dict) and "error" in s.result]
    if errors:
        return f"{errors[0].tool} returned an error: {errors[0].result['error']}"
    return ""


def run_plan(plan: Plan, agent: Agent, stop_on_failure: bool = False) -> Plan:
    """Carry out a plan one step at a time with one agent.

    A failed step marks the steps that need it as skipped. With
    stop_on_failure=True everything after the first failure is skipped,
    which is the safer choice when the steps change data.
    """
    failed: set[int] = set()
    stop = False
    for s in plan.steps:
        if stop or any(d in failed for d in s.depends_on):
            s.status, s.answer = "skipped", "skipped because an earlier step failed"
            failed.add(s.n)
            continue
        result = agent.run(s.task)
        s.run_id = result.run_id
        s.tools_used = [c.tool for c in result.tool_calls]
        s.answer = result.answer
        why = step_failed(result)
        if why:
            s.status, s.answer = "failed", f"{why}. {result.answer}"
            failed.add(s.n)
            stop = stop_on_failure
        else:
            s.status = "done"
    return plan


def plan_report(plan: Plan, width: int = 300) -> str:
    """A short text report of a finished plan, step by step."""
    lines = [f"Goal: {plan.goal}"]
    for s in plan.steps:
        text = " ".join(s.answer.split())
        lines.append(f"{s.n}. [{s.status}] {s.task}\n   {text[:width]}{' ...' if len(text) > width else ''}")
    return "\n".join(lines)


def plan_summary(plan: Plan) -> dict[str, Any]:
    counts = {k: sum(1 for s in plan.steps if s.status == k) for k in ("done", "failed", "skipped", "planned")}
    return {"goal": plan.goal, "steps": len(plan.steps), **counts}

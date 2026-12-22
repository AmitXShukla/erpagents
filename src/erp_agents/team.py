"""A team of agents: specialists for each module and a supervisor.

One agent with forty tools gets confused, and it can reach everything.
A team splits the work the way the finance team does:

- the ledger agent knows the general ledger (book 1),
- the buying agent knows procure to pay (book 2),
- the selling agent knows order to cash (book 3),
- the documents agent searches policies, contracts and invoice texts.

A supervisor agent has one tool per specialist. It does not look at the
ERP itself. It decides who should answer, passes the question on and puts
the answers together. Each hand-off is logged, with the run id of the
specialist's own run, so the audit trail (chapter 22) can follow it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .agent import Agent, AgentResult
from .tools import Tool, ToolBox, tool

SUPERVISOR_SYSTEM = """You lead a team of finance agents at Pinecrest Outfitters.
You cannot see the ERP yourself. Pass each part of the question to the
team member who owns that area, then combine their answers. Say which
member gave which part. If no member fits, say so."""


def agent_as_tool(agent: Agent, name: str, description: str, keywords: tuple[str, ...] = (),
                  supervisor: str = "supervisor") -> Tool:
    """Wrap an agent so another agent can call it like a tool.

    The tool takes one argument, the question, runs the agent and returns
    its answer with the tools it used and its run id.
    """

    def ask(question: str) -> dict:
        log = agent.log
        if log is not None:
            log.record(log.current_run or "-", supervisor, "handoff", tool=name,
                       arguments={"question": question})
        result = agent.run(question)
        return {"member": name, "answer": result.answer,
                "tools_used": [c.tool for c in result.tool_calls],
                "run_id": result.run_id, "stopped": result.stopped}

    ask.__name__ = name
    ask.__doc__ = f"""{description}

    Args:
        question: the question for this team member, in plain words
    """
    return tool(ask, name=name, description=description, keywords=keywords)


@dataclass
class Member:
    name: str
    agent: Agent
    description: str
    keywords: tuple[str, ...] = ()


class Team:
    """A supervisor agent whose tools are the team members."""

    def __init__(self, model, members: list[Member], system: str = SUPERVISOR_SYSTEM, log=None,
                 user: str = "", max_steps: int = 4, name: str = "supervisor"):
        self.members = {m.name: m for m in members}
        self.log = log
        tools = [agent_as_tool(m.agent, m.name, m.description, m.keywords, supervisor=name) for m in members]
        self.supervisor = Agent(model, tools, system=system, max_steps=max_steps, name=name, log=log,
                                user=user)

    def run(self, question: str) -> AgentResult:
        return self.supervisor.run(question)

    def ask(self, question: str) -> str:
        return self.run(question).answer

    def roster(self) -> pd.DataFrame:
        return pd.DataFrame([{"member": m.name, "tools": len(m.agent.tools),
                              "tool_names": ", ".join(m.agent.tools.names),
                              "can_propose": any(t.writes for t in m.agent.tools.tools.values())}
                             for m in self.members.values()])


def handoffs(result: AgentResult) -> pd.DataFrame:
    """Who the supervisor asked, what, and which tools the member used."""
    rows = []
    for s in result.tool_calls:
        r: Any = s.result if isinstance(s.result, dict) else {}
        rows.append({"member": s.tool, "question": s.arguments.get("question", ""),
                     "tools_used": ", ".join(r.get("tools_used", [])), "member_run": r.get("run_id", ""),
                     "answer": " ".join(str(r.get("answer", r.get("error", ""))).split())[:120]})
    return pd.DataFrame(rows, columns=["member", "question", "tools_used", "member_run", "answer"])


def _pick(box: ToolBox, names: list[str]) -> list[Tool]:
    return [box[n] for n in names if n in box]


def pinecrest_team(erp, model, log=None, index=None, user: str = "") -> Team:
    """The four specialists and a supervisor, all using the same model.

    Each member gets only the tools of its own module (least privilege).
    Pass a DocumentIndex as index to reuse one that is already built.
    """
    from .documents import DocumentIndex, document_tools, pinecrest_documents
    from .erp_tools import erp_toolbox
    from .ledger_tools import ledger_toolbox

    erp_box = erp_toolbox(erp)
    led_box = ledger_toolbox(erp)
    index = index or DocumentIndex(pinecrest_documents(erp))

    ledger = Agent(model, _pick(erp_box, ["cash_balance", "account_balance", "trial_balance"])
                   + list(led_box.tools.values()), name="ledger_agent", log=log, user=user)
    buying = Agent(model, _pick(erp_box, ["find_supplier", "payables_open", "supplier_invoices",
                                          "match_exceptions", "open_purchase_orders"]),
                   name="buying_agent", log=log, user=user)
    selling = Agent(model, _pick(erp_box, ["sales_summary", "find_customer", "customer_balance",
                                           "receivables_aging", "stock_on_hand"]),
                    name="selling_agent", log=log, user=user)
    docs = Agent(model, document_tools(index), name="documents_agent", log=log, user=user)

    members = [
        Member("ledger_agent", ledger,
               "Answers questions about the general ledger: cash, account balances, the trial balance, "
               "budget versus actual, account activity and the income statement.",
               ("ledger", "cash", "budget", "account", "income", "expense", "profit", "balance")),
        Member("buying_agent", buying,
               "Answers questions about buying: suppliers, purchase orders, supplier invoices, what "
               "Pinecrest owes and invoices that failed the three-way match.",
               ("buying", "supplier", "suppliers", "purchase", "payables", "owe", "match", "vendor")),
        Member("selling_agent", selling,
               "Answers questions about selling: sales, customers, what customers owe, the receivables "
               "aging and stock on hand.",
               ("selling", "sales", "customer", "customers", "receivables", "aging", "stock", "sold")),
        Member("documents_agent", docs,
               "Searches Pinecrest's policies, contracts and invoice texts and quotes them.",
               ("policy", "policies", "contract", "agreement", "terms", "document", "documents", "rule")),
    ]
    return Team(model, members, log=log, user=user)

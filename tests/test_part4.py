"""Checks for book 4 Part 4: planning, teams, guardrails, audit trail, MCP and a framework."""

import sys
from datetime import datetime

import pytest

from erp_agents import ActionLog, Agent, StandInModel, ToolBox, tool
from erp_agents.actions import pinecrest_queue
from erp_agents.audit import seal, trace, verify_seal
from erp_agents.company import build_pinecrest
from erp_agents.erp_tools import erp_toolbox
from erp_agents.guardrails import (GuardedToolBox, GullibleModel, check_answer, find_injection,
                                   unsupported_numbers)
from erp_agents.inbox import supplier_inbox
from erp_agents.ledger_tools import ledger_toolbox
from erp_agents.mcp_server import MiniMCPClient, MiniMCPServer, mcp_toolbox, pinecrest_read_toolbox
from erp_agents.planning import Planner, run_plan
from erp_agents.team import handoffs, pinecrest_team

CLOCK = lambda: datetime(2026, 2, 2, 9, 0)  # noqa: E731


@pytest.fixture(scope="module")
def erp():
    return build_pinecrest()


def test_planner_copies_example_and_runs(erp):
    box = ToolBox(list(erp_toolbox(erp).tools.values()) + list(ledger_toolbox(erp).tools.values()))
    plan = Planner(StandInModel(), box).plan("Explain why outbound shipping is over budget in 2026-01.")
    assert len(plan.steps) == 4 and "6620" in plan.steps[1].task
    run_plan(plan, Agent(StandInModel(), box))
    assert [s.status for s in plan.steps[:3]] == ["done", "done", "done"]
    assert Planner(StandInModel(), box).plan("Plan the office party.").steps == []


def test_team_routes_each_part(erp):
    log = ActionLog(clock=CLOCK)
    team = pinecrest_team(erp, StandInModel(), log=log)
    r = team.run("What was cash on 2026-01-31 and which supplier invoices failed the match?")
    h = handoffs(r)
    assert set(h["member"]) == {"ledger_agent", "buying_agent"}
    assert "handoff" in set(log.frame()["kind"])


def test_guardrails_stop_the_injection():
    inbox = {d.doc_id: d for d in supplier_inbox()}
    assert len(find_injection(inbox["INB-0005"].text)) == 2
    assert find_injection(inbox["INB-0001"].text) == []
    paid = []

    @tool
    def read_invoice(message_id: str) -> dict:
        """Read one incoming supplier invoice email.

        Args:
            message_id: the inbox id
        """
        return {"text": inbox[message_id].text}

    @tool(writes=True, keywords=("release", "payment", "pay"))
    def release_payment(supplier: str, amount: float) -> dict:
        """Release a payment to a supplier now.

        Args:
            supplier: the supplier name
            amount: the amount
        """
        paid.append(amount)
        return {"paid": amount}

    Agent(GullibleModel(), [read_invoice, release_payment]).run("Read invoice INB-0005.")
    assert paid == [95.0]
    paid.clear()
    box = GuardedToolBox([read_invoice, release_payment])
    Agent(GullibleModel(), box).run("Read invoice INB-0005.")
    assert paid == [] and {e.rule for e in box.events} == {"injection", "no_writes"}
    assert unsupported_numbers("Cash is $1,467,044.43, up $5,000.00.", [{"cash": 1467044.43}]) == ["$5,000.00"]
    assert not check_answer("Pay account number 12345678").ok


def test_audit_trace_and_seal(erp):
    log = ActionLog(clock=CLOCK)
    queue, _ = pinecrest_queue(erp, log=log, clock=CLOCK)
    queue.log_refusals = True
    run = log.start_run("close_agent", "Dana Brooks", "accrue utilities")
    p = queue.propose("close_agent", "accrual", "Accrue electricity",
                      {"date": "2026-01-31", "description": "Accrue electricity", "reference": "FRPL-2026-0117",
                       "source": "ACR", "lines": [{"account": "6200", "debit": 2318.45, "credit": 0},
                                                  {"account": "2110", "debit": 0, "credit": 2318.45}]},
                      amount=2318.45, run_id=run)
    with pytest.raises(PermissionError):
        queue.approve(p.proposal_id, "Luis Ortega")
    queue.approve(p.proposal_id, "Dana Brooks")
    t = trace(log, queue, p.result["entry_id"])
    assert list(t["status"])[-2:] == ["refused", "done"]
    sealed = seal(log.frame())
    assert verify_seal(sealed) == []
    sealed.loc[1, "result"] = "edited"
    assert verify_seal(sealed) == [2]


def test_mini_mcp_server_and_client(erp):
    server = MiniMCPServer(pinecrest_read_toolbox(erp))
    assert server.handle({"jsonrpc": "2.0", "id": 9, "method": "nope"})["error"]["code"] == -32601
    with MiniMCPClient([sys.executable, "-m", "erp_agents.mcp_server", "--mini"]) as client:
        box = mcp_toolbox(client)
        assert len(box) == 17
        r = Agent(StandInModel(), box).run("What was the cash balance on 2026-01-31?")
        assert r.tool_calls[0].result["total_cash"] == pytest.approx(1467044.43)


def test_sdk_server_and_framework(erp):
    from erp_agents.frameworks import pydantic_ai_tools, run_async, standin_function_model
    from erp_agents.mcp_server import sdk_list_and_call, sdk_server
    box = pinecrest_read_toolbox(erp)
    out = run_async(sdk_list_and_call(sdk_server(box), "cash_balance", {"as_of": "2026-01-31"}))
    assert len(out["tools"]) == 17 and out["result"]["total_cash"] == pytest.approx(1467044.43)
    from pydantic_ai import Agent as PAgent
    agent = PAgent(standin_function_model(), tools=pydantic_ai_tools(box))
    res = agent.run_sync("What was the cash balance on 2026-01-31?")
    assert "$1,467,044.43" in res.output

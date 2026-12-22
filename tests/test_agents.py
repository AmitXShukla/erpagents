"""Checks for the erp_agents package (book 4)."""

import json
from datetime import date
from decimal import Decimal

import httpx
import pytest
from sqlalchemy import create_engine, text

from erp_agents import (ActionLog, Agent, AnthropicModel, ApprovalQueue, OllamaModel, OpenAICompatibleModel,
                        RecordingModel, ReplayModel, Reply, StandInModel, ToolBox, ToolCall, tool)
from erp_agents.company import build_pinecrest
from erp_agents.erp_tools import erp_toolbox


@pytest.fixture(scope="module")
def erp():
    return build_pinecrest()


@tool
def stock_left(sku: str, location: str = "DEN") -> int:
    """Units of a product on the shelf.

    Args:
        sku: The product code, like TNT-1001.
        location: DEN or RNO.
    """
    if sku == "BAD":
        raise ValueError("no such product")
    return 7


def test_tool_schema_from_hints_and_docstring():
    s = stock_left.schema()
    assert s["name"] == "stock_left"
    assert s["description"] == "Units of a product on the shelf."
    props = s["parameters"]["properties"]
    assert props["sku"] == {"type": "string", "description": "The product code, like TNT-1001."}
    assert props["location"]["default"] == "DEN"
    assert s["parameters"]["required"] == ["sku"]

    @tool
    def balance_on(as_of: date, account: str | None = None) -> float:
        """Balance on a date."""
        return 1.0
    p = balance_on.schema()["parameters"]["properties"]
    assert p["as_of"] == {"type": "string", "format": "date"}
    assert p["account"]["type"] == "string"


def test_toolbox_returns_errors_instead_of_crashing():
    box = ToolBox([stock_left])
    assert box.call("stock_left", {"sku": "TNT-1001"}) == 7
    assert "error" in box.call("no_such_tool", {})
    bad = box.call("stock_left", {})
    assert bad["error"] == "The arguments are not valid." and "sku" in bad["problems"][0]
    assert "no such product" in box.call("stock_left", {"sku": "BAD"})["error"]


def test_pinecrest_books_balance_and_tie_out(erp):
    tb = erp.gl.trial_balance(erp.as_of)
    assert round(tb.debit.sum(), 2) == round(tb.credit.sum(), 2)
    assert erp.o2c.reconcile(erp.as_of)["difference"] == 0
    assert (erp.p2p.reconcile(erp.as_of).difference == 0).all()
    statuses = {k: v.status for k, v in erp.p2p.invoices.items()}
    assert statuses["VCH-260002"] == "exception" and statuses["VCH-260003"] == "exception"
    a, b = erp.notes["duplicate_pair"]
    assert erp.p2p.invoices[a].total == erp.p2p.invoices[b].total
    assert "2025-12" in erp.gl.closed_periods
    assert len(erp.o2c.orders) > 2500


def test_standin_picks_tool_and_chains_a_lookup(erp):
    agent = Agent(StandInModel(), erp_toolbox(erp))
    r = agent.run("How much does Lake Champlain Outdoor owe us at the end of January 2026?")
    assert [s.tool for s in r.tool_calls] == ["find_customer", "customer_balance"]
    assert r.tool_calls[1].arguments == {"customer_id": "CUS-W006", "as_of": "2026-01-31"}
    assert "$14,492.50" in r.answer
    r2 = agent.run("What was our cash balance on 2026-01-31?")
    assert r2.tool_calls[0].tool == "cash_balance" and r2.stopped == "answered"
    r3 = agent.run("Write a poem about tents")
    assert not r3.tool_calls


class LoopingModel:
    name = "looper"

    def chat(self, messages, tools=None):
        return Reply("", [ToolCall("c", "stock_left", {"sku": "TNT-1001"})], self.name)


def test_agent_stops_at_step_limit():
    r = Agent(LoopingModel(), [stock_left], max_steps=3).run("loop")
    assert r.stopped == "max_steps" and len(r.tool_calls) == 3


def _mock(handler):
    return httpx.MockTransport(handler)


CONVO = [{"role": "system", "content": "Be brief."},
         {"role": "user", "content": "Stock of TNT-1001?"},
         {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "stock_left",
                                                              "arguments": {"sku": "TNT-1001"}}]},
         {"role": "tool", "tool_call_id": "c1", "name": "stock_left", "content": "7"}]


def test_ollama_request_and_reply_format():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "",
                                         "tool_calls": [{"function": {"name": "stock_left",
                                                                      "arguments": {"sku": "TNT-1002"}}}]},
                                         "prompt_eval_count": 50, "eval_count": 9})
    m = OllamaModel("qwen3", transport=_mock(handler))
    r = m.chat(CONVO, [stock_left.schema()])
    assert seen["tools"][0]["function"]["name"] == "stock_left" and seen["stream"] is False
    assert seen["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"sku": "TNT-1001"}
    assert r.tool_calls[0].arguments == {"sku": "TNT-1002"} and r.usage["input_tokens"] == 50


def test_openai_compatible_request_and_reply_format():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "7 units."}}],
                                         "usage": {"prompt_tokens": 60, "completion_tokens": 3}})
    m = OpenAICompatibleModel("some-model", transport=_mock(handler))
    r = m.chat(CONVO, [stock_left.schema()])
    assert seen["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"sku": "TNT-1001"}'
    assert seen["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "7"}
    assert r.content == "7 units." and r.usage["output_tokens"] == 3


def test_anthropic_request_and_reply_format():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Checking."},
                                                     {"type": "tool_use", "id": "tu1", "name": "stock_left",
                                                      "input": {"sku": "TNT-1003"}}],
                                         "usage": {"input_tokens": 70, "output_tokens": 12}})
    m = AnthropicModel("some-model", transport=_mock(handler))
    r = m.chat(CONVO, [stock_left.schema()])
    assert seen["system"] == "Be brief."
    assert seen["tools"][0]["input_schema"]["required"] == ["sku"]
    assert seen["messages"][1]["content"][0]["type"] == "tool_use"
    assert seen["messages"][2]["content"][0] == {"type": "tool_result", "tool_use_id": "c1", "content": "7"}
    assert r.content == "Checking." and r.tool_calls[0].id == "tu1"


def test_record_then_replay(tmp_path):
    class Fixed:
        name = "fixed"

        def chat(self, messages, tools=None):
            return Reply("Recorded answer.", [], self.name)
    path = tmp_path / "ch99.json"
    rec = RecordingModel(Fixed(), path)
    Agent(rec, [stock_left]).run("Anything?")
    replay = ReplayModel(path, fallback=StandInModel())
    assert Agent(replay, [stock_left]).ask("Anything?") == "Recorded answer."
    assert replay.hits == 1
    Agent(replay, [stock_left]).ask("Stock of TNT-1001?")
    assert replay.misses >= 1


def test_action_log_and_approvals():
    log = ActionLog()
    agent = Agent(StandInModel(), [stock_left], log=log, name="stock-agent", user="Sam Whitfield")
    agent.run("How many units of TNT-1001 are left on the shelf?")
    df = log.frame()
    assert list(df.kind) == ["question", "tool_call", "answer"]
    engine = create_engine("sqlite://")
    assert log.save(engine) == 3
    with engine.connect() as con:
        assert con.execute(text("select count(*) from agent_action")).scalar() == 3

    posted = []
    queue = ApprovalQueue(log)
    queue.register("note", lambda payload: posted.append(payload) or "done")
    p = queue.propose("stock-agent", "note", "Write a note", {"text": "hello"}, amount=Decimal("1.50"))
    with pytest.raises(PermissionError):
        queue.approve(p.proposal_id, "stock-agent")
    queue.approve(p.proposal_id, "Dana Brooks")
    assert p.status == "done" and posted == [{"text": "hello", "approved_by": "Dana Brooks"}]
    assert queue.frame().status.tolist() == ["done"]

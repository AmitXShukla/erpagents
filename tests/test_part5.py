"""Checks for book 4 Part 5: question sets, SQL and search tests, cost and caching, routing,
monitoring and the agent API."""

from datetime import datetime

import pytest

from erp_agents import Agent, StandInModel, ToolBox
from erp_agents.company import build_pinecrest
from erp_agents.costs import EXAMPLE_PRICES, CachedModel, CachedToolBox, cost_of
from erp_agents.erp_tools import erp_toolbox
from erp_agents.evals import SEARCH_CASES, SQL_CASES, eval_summary, run_evals, run_search_evals, same_result
from erp_agents.ledger_tools import ledger_toolbox
from erp_agents.monitor import check_alerts, daily_metrics, run_table, simulate_week
from erp_agents.routing import FallbackModel, OfflineModel, Route, RouterModel, is_sensitive


@pytest.fixture(scope="module")
def erp():
    return build_pinecrest()


@pytest.fixture(scope="module")
def box(erp):
    return ToolBox(list(erp_toolbox(erp).tools.values()) + list(ledger_toolbox(erp).tools.values()))


def test_question_set(box):
    df = run_evals(lambda: Agent(StandInModel(), box))
    s = eval_summary(df)
    assert s["cases"] == 20 and 0.8 <= s["pass_rate"] < 1.0
    assert not df.set_index("case_id").loc["Q20", "passed"]          # the stand-in misses this wording


def test_sql_and_search(erp, tmp_path):
    from erp_agents.db import export_erp, get_engine
    eng = get_engine(f"sqlite:///{tmp_path / 'p.db'}")
    export_erp(erp, eng)
    assert all(same_result(eng, c.gold_sql, c.gold_sql)[0] for c in SQL_CASES)
    assert not same_result(eng, SQL_CASES[0].gold_sql, "SELECT 1 AS x")[0]
    from erp_agents.documents import DocumentIndex, pinecrest_documents
    res = run_search_evals(DocumentIndex(pinecrest_documents(erp)))
    assert len(res) == len(SEARCH_CASES) and res["rr"].mean() > 0.6


def test_cost_and_caches(box):
    model = CachedModel(StandInModel())
    agent = Agent(model, box)
    agent.run("What was the cash balance on 2026-01-31?")
    second = agent.run("What was the cash balance on 2026-01-31?")
    assert model.hits == 2 and second.usage["input_tokens"] == 0
    assert cost_of({"input_tokens": 1_000_000, "output_tokens": 0}, EXAMPLE_PRICES["large-hosted (example)"]) == 3.0
    t = [0.0]
    tb = CachedToolBox(list(box.tools.values()), ttl_seconds=60, clock=lambda: t[0])
    tb.call("cash_balance", {"as_of": "2026-01-31"})
    tb.call("cash_balance", {"as_of": "2026-01-31"})
    t[0] = 120
    tb.call("cash_balance", {"as_of": "2026-01-31"})
    assert (tb.hits, tb.misses) == (1, 2)


def test_router_and_fallback(box):
    local, hosted = StandInModel(), StandInModel()
    local.name, hosted.name = "local", "hosted"
    router = RouterModel([Route("sensitive", is_sensitive, local)], default=hosted)
    Agent(router, box).run("What was the cash balance on 2026-01-31?")
    Agent(router, box).run("Which bank account does Cascade use for remit?")
    assert list(router.decisions_frame()["route"])[0] == "default"
    assert "sensitive" in set(router.decisions_frame()["route"])
    fb = FallbackModel([OfflineModel(), local])
    r = Agent(fb, box).run("What was the cash balance on 2026-01-31?")
    assert r.tool_calls and fb.failures and fb.used[0] == "local"


def test_monitoring(box):
    log = simulate_week(lambda m, l, u: Agent(m, box, log=l, user=u, name="finance_agent"))
    runs = run_table(log.frame())
    daily = daily_metrics(runs)
    assert len(runs) == 120 and len(daily) == 5
    alerts = check_alerts(daily)
    assert set(alerts["day"].astype(str)) == {"2026-02-05"}


def test_api(erp):
    from fastapi.testclient import TestClient
    from erp_agents.api import AgentService, create_app
    c = TestClient(create_app(AgentService(erp=erp, model=StandInModel(), clock=lambda: datetime(2026, 2, 2, 9))))
    assert c.post("/ask", json={"question": "hi"}).status_code == 401
    luis = {"X-Api-Key": "demo-luis"}
    r = c.post("/ask", json={"question": "Propose a voucher for INB-0002."}, headers=luis).json()
    assert r["tool_calls"][0]["tool"] == "propose_voucher"
    assert c.post("/proposals/PRP-0001/approve", headers=luis).json()["status"] == "done"
    assert c.post("/proposals/PRP-0001/approve", headers=luis).status_code == 409
    assert c.get("/inbox").status_code == 200

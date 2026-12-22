"""Checks for book 4 Part 2: reporting database, SQL guard, ledger tools, documents, graph, memory."""

from datetime import date

import pytest
from sqlalchemy import create_engine

from erp_agents import Agent, StandInModel, ToolBox
from erp_agents.company import build_pinecrest
from erp_agents.db import SQLGuard, UnsafeSQLError, export_erp, readonly_engine, run_select, sql_tools
from erp_agents.documents import DocumentIndex, pinecrest_documents
from erp_agents.graph import build_graph, graph_tools
from erp_agents.ledger_tools import ledger_toolbox
from erp_agents.memory import Conversation, MemoryStore, redact
from erp_agents.erp_tools import erp_toolbox


@pytest.fixture(scope="module")
def erp():
    return build_pinecrest()


def test_export_and_readonly(erp, tmp_path):
    url = f"sqlite:///{tmp_path / 'r.db'}"
    counts = export_erp(erp, create_engine(url)).set_index("table")["rows"]
    assert counts["voucher_header"] == 9 and counts["po_header"] == 5
    ro = readonly_engine(url)
    df = run_select(ro, "SELECT invoice_no FROM voucher_header WHERE supplier_id = 'SUP-0007' ORDER BY invoice_date")
    assert df.invoice_no.tolist() == ["WP-122025", "WP122025"]
    with pytest.raises(Exception):
        with ro.begin() as con:
            con.exec_driver_sql("DELETE FROM budget")


@pytest.mark.parametrize("sql", ["DELETE FROM account", "SELECT 1; DROP TABLE account",
                                 "SELECT * FROM sqlite_master", "UPDATE budget SET amount = 0"])
def test_guard_blocks(sql):
    with pytest.raises(UnsafeSQLError):
        SQLGuard().check(sql)


def test_guard_adds_limit():
    assert SQLGuard(max_rows=50).check("SELECT * FROM journal_line").endswith("LIMIT 50")


def test_standin_copies_closest_example(erp, tmp_path):
    url = f"sqlite:///{tmp_path / 'r.db'}"
    export_erp(erp, create_engine(url))
    system = ("Examples:\nQuestion: How many supplier invoices did each supplier send in January 2026?\n"
              "SQL: SELECT supplier_id, COUNT(*) AS n FROM voucher_header WHERE invoice_date BETWEEN "
              "'2026-01-01' AND '2026-01-31' GROUP BY supplier_id\n")
    r = Agent(StandInModel(), sql_tools(readonly_engine(url)), system=system).run(
        "How many invoices did each supplier send between 2026-01-15 and 2026-01-31?")
    assert "'2026-01-15' AND '2026-01-31'" in r.tool_calls[0].arguments["sql"]


def test_budget_and_activity(erp):
    box = ledger_toolbox(erp)
    rows = {r["account"]: r for r in box.call("budget_vs_actual", {"period": "2026-01"})["rows"]}
    assert rows["6620"]["actual"] == pytest.approx(82520.70) and rows["6620"]["variance"] > 40000
    act = box.call("account_activity", {"account": "6620", "start": "2026-01-01", "end": "2026-01-31"})
    assert {r["reference"] for r in act["rows"]} == {"VCH-260102", "VCH-260104"}


def test_document_search(erp):
    idx = DocumentIndex(pinecrest_documents(erp))
    assert idx.search("duplicate invoice check", 1)[0]["doc_id"] == "POL-AP-01"
    assert idx.search("Cascade invoice goods not shipped", 1)[0]["doc_id"] == "CON-SUP-0003"


def test_graph(erp):
    g = build_graph(erp)
    box = ToolBox(graph_tools(g))
    path = box.call("graph_path", {"from_node": "RUN-0130-002", "to_node": "SUP-0007"})
    assert [p["node"] for p in path] == ["payment:RUN-0130-002", "voucher:VCH-260104", "supplier:SUP-0007"]
    waiting = box.call("orders_waiting_on_supplier", {"supplier": "SUP-0002"})
    assert any(w["order"] == "SO-W260012" for w in waiting)


def test_memory(erp):
    conv = Conversation(Agent(StandInModel(), erp_toolbox(erp)), max_tokens=600)
    conv.ask("What was our cash balance on 2026-01-31?")
    r = conv.ask("And on 2026-01-15?")
    assert r.tool_calls[0].arguments == {"as_of": "2026-01-15"}
    conv.ask("Which supplier invoices failed the match?")
    assert conv.dropped >= 1
    assert "[email removed]" in redact("write to a.b@example.com")
    store = MemoryStore(create_engine("sqlite://"))
    store.remember("Northfork", "Price on line 3 is wrong", "Sam Whitfield", date(2026, 2, 2), date(2026, 2, 28))
    assert store.recall("Northfork price", date(2026, 2, 3))
    assert not store.recall("Northfork price", date(2026, 3, 3))

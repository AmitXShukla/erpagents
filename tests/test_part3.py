"""Checks for book 4 Part 3: approvals with limits, handlers, inboxes, reorder report."""

import pytest

from erp_agents import ActionLog
from erp_agents.actions import ApprovalPolicy, pinecrest_queue
from erp_agents.company import build_pinecrest
from erp_agents.inbox import check_invoice, customer_inbox, parse_invoice, supplier_inbox
from erp_agents.stock import reorder_report


@pytest.fixture()
def erp():
    return build_pinecrest()


def test_inbox_checks(erp):
    found = {d.doc_id: {f["check"] for f in check_invoice(erp, parse_invoice(d.text))["findings"]}
             for d in supplier_inbox()}
    assert found["INB-0001"] == set() and found["INB-0002"] == set()
    assert "unknown_supplier" in found["INB-0003"]
    assert "possible_duplicate" in found["INB-0004"]
    assert {"bank_change", "suspicious_text"} <= found["INB-0005"]
    assert len(customer_inbox()) == 3


def test_policy_limits_and_handlers(erp):
    queue, outbox = pinecrest_queue(erp, ActionLog())
    p = queue.propose("invoice-agent", "supplier_voucher", "Westline January bill",
                      {"voucher_id": "VCH-260201", "supplier_id": "SUP-0007", "invoice_no": "WP-012026",
                       "invoice_date": "2026-02-02", "lines": [{"amount": 39870.10, "account": "6620"}]},
                      amount=39870.10)
    with pytest.raises(PermissionError):
        queue.approve(p.proposal_id, "Luis Ortega")
    assert queue.approve(p.proposal_id, "Dana Brooks").status == "done"
    assert erp.p2p.invoices["VCH-260201"].status == "posted"
    e = queue.propose("collections-agent", "customer_email", "Reminder", {"to": "CUS-W006", "subject": "s", "body": "b"})
    queue.approve(e.proposal_id, "Priya Raman")
    assert outbox.messages[0]["status"] == "approved, not sent"
    assert ApprovalPolicy().who_can_approve("purchase_order", 60000) == ["Grace Kim"]
    tb = erp.gl.trial_balance()
    assert round(tb.debit.sum(), 2) == round(tb.credit.sum(), 2)


def test_reorder_report(erp):
    r = reorder_report(erp)
    hat = r[(r.sku == "HAT-5003") & (r.location == "DEN")].iloc[0]
    assert hat.backordered > 0 and hat.suggested_qty > 0

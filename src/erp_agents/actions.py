"""Turning approved proposals into ERP actions, with Pinecrest's approval rules.

An agent only proposes. This module decides two things:

- who may approve which proposal (ApprovalPolicy, from Pinecrest's
  accounts payable and credit policies), and
- what happens when a proposal is approved (the handlers): our own code
  posts the journal entry, enters the voucher, creates the purchase order,
  or puts the email in the outbox.

Emails are never sent by this book's code. An approved email waits in the
Outbox, where a real system would hand it to the mail server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

import pandas as pd

from erp_gl import JournalEntry
from erp_p2p import InvoiceLine, SupplierInvoice

from .audit import ApprovalQueue, Proposal
from .company import PinecrestERP

ROLES = {
    "Luis Ortega": "ap_clerk",
    "Dana Brooks": "controller",
    "Grace Kim": "cfo",
    "Priya Raman": "credit_manager",
    "Sam Whitfield": "buyer",
}

# Highest amount each role may approve, per kind of proposal (POL-AP-01 and POL-CR-01).
INF = float("inf")
LIMITS = {
    "journal_entry":       {"controller": 50000, "cfo": INF},
    "accrual":             {"controller": 50000, "cfo": INF},
    "supplier_voucher":    {"ap_clerk": 5000, "controller": 50000, "cfo": INF},
    "approve_exception":   {"buyer": 5000, "controller": 50000, "cfo": INF},
    "supplier_hold":       {"ap_clerk": INF, "controller": INF, "cfo": INF},
    "supplier_email":      {"ap_clerk": INF, "controller": INF, "cfo": INF},
    "customer_email":      {"credit_manager": INF, "controller": INF, "cfo": INF},
    "release_credit_hold": {"credit_manager": INF},
    "purchase_order":      {"buyer": 50000, "cfo": INF},
    "close_period":        {"cfo": INF},
}


class ApprovalPolicy:
    """Raises PermissionError when a person may not approve a proposal."""

    def __init__(self, roles: dict[str, str] = ROLES, limits: dict = LIMITS):
        self.roles, self.limits = roles, limits

    def allowed(self, kind: str, approver: str, amount: float | None) -> tuple[bool, str]:
        role = self.roles.get(approver)
        if role is None:
            return False, f"{approver} is not a known approver."
        rule = self.limits.get(kind)
        if rule is None:
            return False, f"No approval rule for {kind} proposals."
        if role not in rule:
            return False, f"A {role} cannot approve {kind} proposals."
        if amount is not None and abs(amount) > rule[role]:
            return False, f"{amount:,.2f} is above the {role} limit of {rule[role]:,.0f} for {kind}."
        return True, "ok"

    def __call__(self, proposal: Proposal, approver: str) -> None:
        ok, why = self.allowed(proposal.kind, approver, proposal.amount)
        if not ok:
            raise PermissionError(why)

    def who_can_approve(self, kind: str, amount: float | None) -> list[str]:
        return [p for p in self.roles if self.allowed(kind, p, amount)[0]]


@dataclass
class Outbox:
    """Approved emails wait here. Nothing in this book sends them."""
    messages: list[dict] = field(default_factory=list)

    def add(self, to: str, subject: str, body: str, approved_by: str, related: str = "") -> dict:
        msg = {"message_id": f"MSG-{len(self.messages) + 1:04d}", "to": to, "subject": subject,
               "body": body, "approved_by": approved_by, "related": related, "status": "approved, not sent"}
        self.messages.append(msg)
        return msg

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.messages, columns=["message_id", "to", "subject", "approved_by", "related", "status"])


def journal_from_payload(payload: dict) -> JournalEntry:
    """payload: {date, description, reference, source, lines: [{account, debit, credit, department}]}"""
    je = JournalEntry(date.fromisoformat(str(payload["date"])), payload["description"],
                      source=payload.get("source", "AG"), reference=payload.get("reference", ""))
    for l in payload["lines"]:
        dims = {k: l[k] for k in ("department", "location") if l.get(k)}
        if float(l.get("debit") or 0):
            je.debit(l["account"], Decimal(str(l["debit"])), **dims)
        if float(l.get("credit") or 0):
            je.credit(l["account"], Decimal(str(l["credit"])), **dims)
    return je


def register_erp_handlers(queue: ApprovalQueue, erp: PinecrestERP, outbox: Outbox | None = None) -> Outbox:
    """Teach the queue how to carry out each kind of proposal. Returns the outbox."""
    outbox = outbox or Outbox()
    o2c, p2p, gl = erp.o2c, erp.p2p, erp.gl

    def post_entry(payload):
        e = gl.post(journal_from_payload(payload))
        return {"entry_id": e.entry_id}

    def supplier_voucher(payload):
        if payload["voucher_id"] in p2p.invoices:
            raise ValueError(f"Voucher {payload['voucher_id']} already exists.")
        sup = p2p.suppliers[payload["supplier_id"]]
        v = SupplierInvoice(payload["voucher_id"], payload["invoice_no"], date.fromisoformat(str(payload["invoice_date"])), sup)
        for l in payload["lines"]:
            v.lines.append(InvoiceLine(None, Decimal(1), Decimal(str(l["amount"])), account=l["account"],
                                       department=l.get("department")))
        v = p2p.enter_invoice(v)
        return {"voucher_id": v.voucher_id, "status": v.status, "entry_id": v.entry_id}

    def approve_exception(payload):
        v = p2p.approve_exception(payload["voucher_id"], payload["approved_by"], payload.get("reason", ""))
        return {"voucher_id": v.voucher_id, "status": v.status, "entry_id": v.entry_id}

    def supplier_hold(payload):
        s = p2p.update_supplier(payload["supplier_id"], payload["approved_by"], erp.today, status="on_hold")
        return {"supplier_id": s.supplier_id, "status": s.status}

    def email(payload):
        return outbox.add(payload["to"], payload["subject"], payload["body"], payload["approved_by"],
                          payload.get("related", ""))

    def release_hold(payload):
        o = o2c.release_credit_hold(payload["order_id"], payload["approved_by"], erp.today)
        return {"order_id": o.order_id, "status": o.status}

    def purchase_order(payload):
        po = p2p.create_po(payload["po_id"], date.fromisoformat(str(payload["po_date"])), payload["supplier_id"],
                           buyer=payload["approved_by"])
        for l in payload["lines"]:
            po.add(l["sku"], Decimal(str(l["qty"])), Decimal(str(l["unit_price"])), "1300",
                   department="D300", location=l["location"])
        return {"po_id": po.po_id, "total": float(po.total), "lines": len(po.lines)}

    def close_period(payload):
        e = gl.close_period(payload["period"])
        return {"period": payload["period"], "closing_entry_id": e.entry_id if e else None}

    for kind, fn in [("journal_entry", post_entry), ("accrual", post_entry), ("supplier_voucher", supplier_voucher),
                     ("approve_exception", approve_exception), ("supplier_hold", supplier_hold),
                     ("supplier_email", email), ("customer_email", email), ("release_credit_hold", release_hold),
                     ("purchase_order", purchase_order), ("close_period", close_period)]:
        queue.register(kind, fn)
    return outbox


def pinecrest_queue(erp: PinecrestERP, log=None, clock=None) -> tuple[ApprovalQueue, Outbox]:
    """An approval queue with Pinecrest's policy and all handlers registered."""
    kwargs = {"clock": clock} if clock else {}
    queue = ApprovalQueue(log, policy=ApprovalPolicy(), **kwargs)
    outbox = register_erp_handlers(queue, erp)
    return queue, outbox

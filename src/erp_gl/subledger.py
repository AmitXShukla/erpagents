"""Sub-ledgers and source documents.

A sub-ledger keeps the detail that the general ledger does not:
which customer, which invoice, which due date. Each source document
(an invoice, a payment) creates one journal entry through Ledger.post,
our post_journal(). The sub-ledger remembers the entry_id, so we can
always drill down from the GL to the document, and back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd

from .journal import JournalEntry, money
from .ledger import Ledger


@dataclass(frozen=True)
class Party:
    party_id: str
    name: str
    kind: str            # "customer" or "supplier"
    payment_terms_days: int = 30


@dataclass
class SourceDocument:
    doc_no: str
    doc_date: date
    party: Party
    amount: Decimal
    entry_id: int | None = field(default=None, init=False)

    def __post_init__(self):
        self.amount = money(self.amount)

    def to_journal(self) -> JournalEntry:   # each document type fills this in
        raise NotImplementedError


@dataclass
class CustomerInvoice(SourceDocument):
    """We sold something and the customer will pay later."""
    tax_rate: Decimal = Decimal("0.00")
    revenue_account: str = "4100"
    department: str = "D300"

    @property
    def tax(self) -> Decimal:
        return money(self.amount * Decimal(str(self.tax_rate)))

    @property
    def total(self) -> Decimal:
        return self.amount + self.tax

    @property
    def due_date(self) -> date:
        return self.doc_date + timedelta(days=self.party.payment_terms_days)

    def to_journal(self) -> JournalEntry:
        e = JournalEntry(self.doc_date, f"Invoice {self.doc_no} to {self.party.name}",
                         source="AR", reference=self.doc_no)
        e.debit("1100", self.total, department=self.department)
        e.credit(self.revenue_account, self.amount, department=self.department)
        if self.tax:
            e.credit("2200", self.tax, department=self.department)
        return e


@dataclass
class CashReceipt(SourceDocument):
    """A customer paid one of our invoices."""
    applies_to: str = ""          # the invoice number being paid

    def to_journal(self) -> JournalEntry:
        return (JournalEntry(self.doc_date, f"Receipt from {self.party.name} for {self.applies_to}",
                             source="AR", reference=self.applies_to)
                .debit("1000", self.amount).credit("1100", self.amount))


@dataclass
class SupplierInvoice(SourceDocument):
    """A supplier sent us a bill. In payables this is often called a voucher."""
    expense_account: str = "1200"
    department: str = "D100"

    @property
    def due_date(self) -> date:
        return self.doc_date + timedelta(days=self.party.payment_terms_days)

    def to_journal(self) -> JournalEntry:
        return (JournalEntry(self.doc_date, f"Bill {self.doc_no} from {self.party.name}",
                             source="AP", reference=self.doc_no)
                .debit(self.expense_account, self.amount, department=self.department)
                .credit("2000", self.amount))


@dataclass
class SupplierPayment(SourceDocument):
    applies_to: str = ""

    def to_journal(self) -> JournalEntry:
        return (JournalEntry(self.doc_date, f"Payment to {self.party.name} for {self.applies_to}",
                             source="AP", reference=self.applies_to)
                .debit("2000", self.amount).credit("1000", self.amount))


class SubLedger:
    """Receivables (control account 1100) or payables (control account 2000)."""

    def __init__(self, name: str, control_account: str):
        self.name = name
        self.control_account = control_account
        self.documents: list[SourceDocument] = []

    def post(self, doc: SourceDocument, gl: Ledger) -> SourceDocument:
        entry = gl.post(doc.to_journal())
        doc.entry_id = entry.entry_id
        self.documents.append(doc)
        return doc

    def open_items(self, as_of: date) -> pd.DataFrame:
        """Invoices not yet fully paid on a date, with how many days overdue."""
        invoices = [d for d in self.documents
                    if isinstance(d, (CustomerInvoice, SupplierInvoice)) and d.doc_date <= as_of]
        paid = {}
        for d in self.documents:
            if isinstance(d, (CashReceipt, SupplierPayment)) and d.doc_date <= as_of:
                paid[d.applies_to] = paid.get(d.applies_to, Decimal("0")) + d.amount
        rows = []
        for inv in invoices:
            total = inv.total if isinstance(inv, CustomerInvoice) else inv.amount
            open_amt = total - paid.get(inv.doc_no, Decimal("0"))
            if open_amt > 0:
                rows.append({"doc_no": inv.doc_no, "party": inv.party.name,
                             "doc_date": inv.doc_date, "due_date": inv.due_date,
                             "open_amount": float(open_amt),
                             "days_overdue": max(0, (as_of - inv.due_date).days)})
        return pd.DataFrame(rows, columns=["doc_no", "party", "doc_date", "due_date",
                                           "open_amount", "days_overdue"])

    def reconcile(self, gl: Ledger, as_of: date) -> dict:
        """The sum of open items must equal the GL control account balance."""
        sub_total = money(self.open_items(as_of).open_amount.sum())
        gl_total = gl.balance(self.control_account, as_of=as_of)
        return {"subledger": sub_total, "gl": gl_total, "difference": gl_total - sub_total}


def aging_buckets(open_items: pd.DataFrame) -> pd.Series:
    """Group open amounts into the usual aging buckets."""
    bins = [-1, 0, 30, 60, 90, 10_000]
    labels = ["Current", "1-30", "31-60", "61-90", "90+"]
    bucket = pd.cut(open_items.days_overdue, bins=bins, labels=labels)
    return open_items.groupby(bucket, observed=False).open_amount.sum()

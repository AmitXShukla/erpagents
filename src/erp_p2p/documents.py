"""The documents of procure to pay.

    requisition -> purchase order -> receipt -> supplier invoice -> payment

Only three of them change the general ledger:

    receipt   Dr inventory or expense   Cr GR/IR
    invoice   Dr GR/IR (+ variance)     Cr accounts payable
    payment   Dr accounts payable       Cr cash (and discount)

A requisition and a purchase order are promises, not money moved, so
they create no journal entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from erp_gl import JournalEntry, money

from .accounts import PostingRules

ZERO = Decimal("0.00")


@dataclass(frozen=True)
class Supplier:
    supplier_id: str             # like "SUP-0042"
    name: str
    payment_terms_days: int = 30
    discount_pct: Decimal = ZERO  # for "2/10 net 30": 2% off if paid within discount_days
    discount_days: int = 0
    city: str = ""
    state: str = ""
    tax_id: str = ""             # the supplier's tax number, used to spot duplicates
    status: str = "active"       # active, on_hold, inactive
    remit_to: str = ""           # where payments go, like "ACH ****4821" (never the full number)
    category: str = ""           # what we mostly buy from them, like "PPE"


# ---------------------------------------------------------------- requisition
@dataclass
class RequisitionLine:
    item_id: str
    qty: Decimal
    need_by: date | None = None

    def __post_init__(self):
        self.qty = Decimal(str(self.qty))
        if self.qty <= 0:
            raise ValueError("A requisition line needs a quantity above zero.")


@dataclass
class Requisition:
    req_id: str
    req_date: date
    requester: str
    department: str
    location: str
    lines: list[RequisitionLine] = field(default_factory=list)
    status: str = "draft"        # draft -> submitted -> approved / rejected -> ordered
    approved_by: str = ""

    def add(self, item_id: str, qty, need_by: date | None = None) -> "Requisition":
        self.lines.append(RequisitionLine(item_id, qty, need_by))
        return self


# ---------------------------------------------------------------- material service request
@dataclass
class MSRLine:
    item_id: str
    qty: Decimal

    def __post_init__(self):
        self.qty = Decimal(str(self.qty))
        if self.qty <= 0:
            raise ValueError("An MSR line needs a quantity above zero.")


@dataclass
class MaterialServiceRequest:
    """An internal request: move stocked items from a storeroom (usually the
    distribution center) to a department. No supplier is involved, so it is
    not a purchase. When the items leave the storeroom we **issue** them:
    their value moves from inventory to the department's expense."""
    msr_id: str
    msr_date: date
    department: str
    to_location: str
    from_location: str = "DC1"
    requester: str = ""
    lines: list[MSRLine] = field(default_factory=list)
    status: str = "open"         # open -> issued / backordered
    entry_id: int | None = None

    def add(self, item_id: str, qty) -> "MaterialServiceRequest":
        self.lines.append(MSRLine(item_id, qty))
        return self


# ---------------------------------------------------------------- purchase order
@dataclass
class POLine:
    line_no: int
    item_id: str
    qty: Decimal
    unit_price: Decimal
    account: str                 # inventory for stocked items, an expense account otherwise
    department: str | None = None
    location: str | None = None
    qty_received: Decimal = ZERO
    qty_invoiced: Decimal = ZERO

    def __post_init__(self):
        self.qty = Decimal(str(self.qty))
        self.unit_price = Decimal(str(self.unit_price))

    @property
    def amount(self) -> Decimal:
        return money(self.qty * self.unit_price)

    @property
    def open_qty(self) -> Decimal:
        return self.qty - self.qty_received


@dataclass
class PurchaseOrder:
    po_id: str
    po_date: date
    supplier: Supplier
    lines: list[POLine] = field(default_factory=list)
    req_id: str = ""
    buyer: str = ""
    status: str = "open"         # open -> partially_received -> received -> closed / cancelled
    revision: int = 0            # goes up by one with every change order

    def add(self, item_id, qty, unit_price, account, department=None, location=None) -> "PurchaseOrder":
        self.lines.append(POLine(len(self.lines) + 1, item_id, qty, unit_price, account,
                                 department, location))
        return self

    def line(self, line_no: int) -> POLine:
        return self.lines[line_no - 1]

    @property
    def total(self) -> Decimal:
        return sum((l.amount for l in self.lines), ZERO)


# ---------------------------------------------------------------- receipt
@dataclass
class ReceiptLine:
    po_line: int
    qty: Decimal                 # quantity accepted into stock
    qty_rejected: Decimal = ZERO  # damaged or wrong items sent back

    def __post_init__(self):
        self.qty = Decimal(str(self.qty))
        self.qty_rejected = Decimal(str(self.qty_rejected))


@dataclass
class Receipt:
    receipt_id: str
    receipt_date: date
    po: PurchaseOrder
    lines: list[ReceiptLine] = field(default_factory=list)
    entry_id: int | None = None

    def add(self, po_line: int, qty, qty_rejected=0) -> "Receipt":
        self.lines.append(ReceiptLine(po_line, qty, qty_rejected))
        return self

    def value(self, line: ReceiptLine) -> Decimal:
        return money(line.qty * self.po.line(line.po_line).unit_price)

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        e = JournalEntry(self.receipt_date,
                         f"Receipt {self.receipt_id} for {self.po.po_id} from {self.po.supplier.name}",
                         source="PO", reference=self.receipt_id)
        for rl in self.lines:
            if rl.qty == 0:
                continue
            pl = self.po.line(rl.po_line)
            amt = self.value(rl)
            e.debit(pl.account, amt, department=pl.department, location=pl.location,
                    memo=f"{pl.item_id} x {rl.qty}")
            e.credit(rules.gr_ir, amt, department=pl.department, location=pl.location,
                     memo=f"{self.po.po_id} line {pl.line_no}")
        return e


# ---------------------------------------------------------------- supplier invoice
@dataclass
class InvoiceLine:
    po_line: int | None          # None for an invoice without a purchase order
    qty: Decimal
    unit_price: Decimal
    account: str | None = None   # only needed for non-PO lines
    department: str | None = None
    location: str | None = None

    def __post_init__(self):
        self.qty = Decimal(str(self.qty))
        self.unit_price = Decimal(str(self.unit_price))

    @property
    def amount(self) -> Decimal:
        return money(self.qty * self.unit_price)


@dataclass
class SupplierInvoice:
    """The bill from the supplier. In many ERPs (PeopleSoft, Oracle)
    the entered invoice is called a **voucher**."""
    voucher_id: str
    invoice_no: str              # the supplier's own number, printed on the bill
    invoice_date: date
    supplier: Supplier
    po: PurchaseOrder | None = None
    lines: list[InvoiceLine] = field(default_factory=list)
    freight: Decimal = ZERO
    tax: Decimal = ZERO
    status: str = "entered"      # entered -> matched / exception -> posted -> partially_paid -> paid
    entry_id: int | None = None
    approved_by: str = ""        # who approved a match exception, if any
    approval_reason: str = ""

    def __post_init__(self):
        self.freight = money(self.freight)
        self.tax = money(self.tax)

    def add(self, po_line, qty, unit_price, **kw) -> "SupplierInvoice":
        self.lines.append(InvoiceLine(po_line, qty, unit_price, **kw))
        return self

    @property
    def merchandise(self) -> Decimal:
        return sum((l.amount for l in self.lines), ZERO)

    @property
    def total(self) -> Decimal:
        return self.merchandise + self.freight + self.tax

    @property
    def due_date(self) -> date:
        return self.invoice_date + timedelta(days=self.supplier.payment_terms_days)

    @property
    def discount_date(self) -> date | None:
        if self.supplier.discount_pct and self.supplier.discount_days:
            return self.invoice_date + timedelta(days=self.supplier.discount_days)
        return None

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        e = JournalEntry(self.invoice_date,
                         f"Invoice {self.invoice_no} from {self.supplier.name}",
                         source="AP", reference=self.voucher_id)
        for il in self.lines:
            if il.po_line is None:     # no purchase order: straight to the expense account
                e.debit(il.account, il.amount, department=il.department, location=il.location)
                continue
            pl = self.po.line(il.po_line)
            at_po_price = money(il.qty * pl.unit_price)
            e.debit(rules.gr_ir, at_po_price, department=pl.department, location=pl.location,
                    memo=f"{self.po.po_id} line {pl.line_no}")
            variance = il.amount - at_po_price
            if variance > 0:
                e.debit(rules.price_variance, variance, department=pl.department,
                        location=pl.location, memo=f"Price above PO on line {pl.line_no}")
            elif variance < 0:
                e.credit(rules.price_variance, -variance, department=pl.department,
                         location=pl.location, memo=f"Price below PO on line {pl.line_no}")
        if self.freight:
            e.debit(rules.freight, self.freight)
        if self.tax:
            e.debit(rules.sales_tax, self.tax)
        e.credit(rules.accounts_payable, self.total, memo=self.supplier.supplier_id)
        return e


# ---------------------------------------------------------------- payment
@dataclass
class Payment:
    payment_id: str
    payment_date: date
    invoice: SupplierInvoice
    amount: Decimal                  # cash that leaves the bank
    discount: Decimal = ZERO          # early payment discount we keep
    method: str = "ACH"               # ACH, check, wire, card
    entry_id: int | None = None

    def __post_init__(self):
        self.amount = money(self.amount)
        self.discount = money(self.discount)

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        e = JournalEntry(self.payment_date,
                         f"Payment {self.payment_id} to {self.invoice.supplier.name}",
                         source="AP", reference=self.invoice.voucher_id)
        e.debit(rules.accounts_payable, self.amount + self.discount,
                memo=self.invoice.supplier.supplier_id)
        e.credit(rules.cash, self.amount, memo=self.method)
        if self.discount:
            e.credit(rules.discounts_taken, self.discount)
        return e

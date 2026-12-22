"""The documents of order to cash.

    sales order -> shipment -> invoice -> payment -> payout

Only four of them change the general ledger:

    shipment  Dr cost of goods sold         Cr inventory
    invoice   Dr accounts receivable        Cr sales, shipping income, sales tax payable
    payment   Dr card clearing (or cash)    Cr accounts receivable
    payout    Dr cash, Dr card fees         Cr card clearing

A sales order is a promise, not money moved, so it creates no journal
entry. (When a shopper pays at checkout, the card is only *authorized*:
the bank holds the money but nothing moves until we ship.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from erp_gl import JournalEntry, money

from .accounts import PostingRules

ZERO = Decimal("0.00")
DEPARTMENT = {"web": "D100", "wholesale": "D200"}


@dataclass(frozen=True)
class Customer:
    customer_id: str             # like "CUS-100245" (web) or "CUS-W001" (wholesale)
    name: str
    channel: str = "web"         # "web" or "wholesale"
    state: str = ""              # where we ship to
    city: str = ""
    email: str = ""
    terms_days: int = 0          # 0 = pay now (card); 30 = "net 30"
    credit_limit: Decimal = ZERO
    tax_exempt: bool = False     # wholesale shops buy to resell: no sales tax
    discount_pct: Decimal = ZERO  # "2/10 net 30": 2% off if paid within discount_days
    discount_days: int = 0
    status: str = "active"       # active, on_hold, closed

    def __post_init__(self):
        if self.channel not in DEPARTMENT:
            raise ValueError(f"Unknown channel {self.channel!r}")
        object.__setattr__(self, "credit_limit", money(self.credit_limit))
        object.__setattr__(self, "discount_pct", Decimal(str(self.discount_pct)))


# ---------------------------------------------------------------- sales order
@dataclass
class OrderLine:
    line_no: int
    sku: str
    qty: int
    list_price: Decimal
    discount_pct: Decimal = ZERO   # from a promo code
    qty_reserved: int = 0          # set aside in a fulfillment center for this order
    qty_shipped: int = 0
    qty_cancelled: int = 0

    def __post_init__(self):
        self.qty = int(self.qty)
        if self.qty <= 0:
            raise ValueError("An order line needs a quantity above zero.")
        self.list_price = money(self.list_price)
        self.discount_pct = Decimal(str(self.discount_pct))

    @property
    def unit_price(self) -> Decimal:
        return money(self.list_price * (1 - self.discount_pct))

    @property
    def amount(self) -> Decimal:
        return money(self.unit_price * self.qty)

    @property
    def discount(self) -> Decimal:
        return money(self.list_price * self.qty) - self.amount

    @property
    def qty_open(self) -> int:
        """Ordered, not shipped and not cancelled."""
        return self.qty - self.qty_shipped - self.qty_cancelled

    @property
    def qty_backordered(self) -> int:
        """Open, but nothing reserved for it yet: we are waiting for stock."""
        return max(self.qty_open - self.qty_reserved, 0)


@dataclass
class SalesOrder:
    order_id: str                # like "SO-240001"
    order_date: date
    customer: Customer
    ship_to_state: str = ""
    lines: list[OrderLine] = field(default_factory=list)
    promo_code: str = ""
    status: str = "open"         # open -> partially_shipped -> shipped / cancelled (or credit_hold)
    payment_method: str = ""     # "card" for web checkout, "" for credit terms
    location: str = ""           # the fulfillment center that holds its stock

    def __post_init__(self):
        if not self.ship_to_state:
            self.ship_to_state = self.customer.state
        if not self.payment_method:
            self.payment_method = "card" if self.customer.terms_days == 0 else "terms"

    @property
    def channel(self) -> str:
        return self.customer.channel

    def add(self, sku: str, qty: int, list_price, discount_pct=ZERO) -> "SalesOrder":
        self.lines.append(OrderLine(len(self.lines) + 1, sku, qty, list_price, discount_pct))
        return self

    def line(self, line_no: int) -> OrderLine:
        return self.lines[line_no - 1]

    @property
    def merchandise(self) -> Decimal:
        return sum((l.amount for l in self.lines), ZERO)

    @property
    def discount(self) -> Decimal:
        return sum((l.discount for l in self.lines), ZERO)


# ---------------------------------------------------------------- shipment
@dataclass
class ShipmentLine:
    order_line: int
    sku: str
    qty: int
    unit_cost: Decimal = ZERO    # average cost when it left the shelf

    @property
    def cost(self) -> Decimal:
        return money(self.unit_cost * self.qty)


@dataclass
class Shipment:
    shipment_id: str             # like "SHP-310001"
    ship_date: date
    order: SalesOrder
    location: str                # the fulfillment center it left from
    lines: list[ShipmentLine] = field(default_factory=list)
    carrier: str = "UPS Ground"
    tracking_no: str = ""
    entry_id: int | None = None
    weight_lb: Decimal = ZERO        # total weight of the box(es)
    carrier_cost: Decimal = ZERO     # what the carrier charges us for this shipment
    carrier_entry_id: int | None = None

    @property
    def cost(self) -> Decimal:
        return sum((l.cost for l in self.lines), ZERO)

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        je = JournalEntry(self.ship_date, f"Goods shipped {self.shipment_id} for {self.order.order_id}",
                          source="OM", reference=self.shipment_id)
        dept = DEPARTMENT[self.order.channel]
        je.debit(rules.cogs, self.cost, department=dept, location=self.location)
        je.credit(rules.inventory, self.cost, location=self.location)
        return je


# ---------------------------------------------------------------- invoice
@dataclass
class InvoiceLine:
    order_line: int
    sku: str
    qty: int
    unit_price: Decimal
    tax: Decimal = ZERO

    @property
    def amount(self) -> Decimal:
        return money(self.unit_price * self.qty)


@dataclass
class SalesInvoice:
    invoice_id: str              # like "INV-510001"
    invoice_date: date
    order: SalesOrder
    shipment: Shipment | None = None
    lines: list[InvoiceLine] = field(default_factory=list)
    shipping: Decimal = ZERO
    status: str = "open"         # open -> partially_paid -> paid (or written_off)
    amount_paid: Decimal = ZERO      # payments, early payment discounts and write-offs
    amount_credited: Decimal = ZERO  # credit memos for returns
    amount_refunded: Decimal = ZERO  # money we sent back (it re-opens what was credited)
    entry_id: int | None = None

    @property
    def customer(self) -> Customer:
        return self.order.customer

    @property
    def merchandise(self) -> Decimal:
        return sum((l.amount for l in self.lines), ZERO)

    @property
    def tax(self) -> Decimal:
        return sum((l.tax for l in self.lines), ZERO)

    @property
    def total(self) -> Decimal:
        return self.merchandise + money(self.shipping) + self.tax

    @property
    def balance_due(self) -> Decimal:
        """What the customer still owes. Below zero means we owe the customer."""
        return self.total - self.amount_paid - self.amount_credited + self.amount_refunded

    @property
    def due_date(self) -> date:
        return self.invoice_date + timedelta(days=self.customer.terms_days)

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        je = JournalEntry(self.invoice_date, f"Invoice {self.invoice_id} to {self.customer.name}",
                          source="AR", reference=self.invoice_id)
        dept = DEPARTMENT[self.order.channel]
        sales = rules.web_sales if self.order.channel == "web" else rules.wholesale_sales
        je.debit(rules.receivables, self.total, department=dept)
        je.credit(sales, self.merchandise, department=dept)
        if self.shipping:
            je.credit(rules.shipping_income, self.shipping, department=dept)
        if self.tax:
            je.credit(rules.sales_tax, self.tax, memo=f"state {self.order.ship_to_state}")
        return je


# ---------------------------------------------------------------- payment and payout
@dataclass
class CustomerPayment:
    payment_id: str              # like "PMT-610001"
    payment_date: date
    invoice: SalesInvoice
    amount: Decimal
    method: str = "card"         # card, ach, check, wire
    discount: Decimal = ZERO     # early payment discount the customer took
    payout_id: str = ""          # card payments: which processor payout included it
    entry_id: int | None = None

    def __post_init__(self):
        self.amount = money(self.amount)
        self.discount = money(self.discount)

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        je = JournalEntry(self.payment_date, f"Payment {self.payment_id} for {self.invoice.invoice_id}",
                          source="AR", reference=self.payment_id)
        account = rules.card_clearing if self.method == "card" else rules.cash
        je.debit(account, self.amount)
        if self.discount:
            je.debit(rules.discounts, self.discount, department=DEPARTMENT[self.invoice.order.channel])
        je.credit(rules.receivables, self.amount + self.discount)
        return je


@dataclass
class Payout:
    """The card processor sends us the money it captured, minus its fees,
    usually one or two days later, as one bank deposit. Card refunds and
    chargebacks since the last payout are taken out of the same deposit."""
    payout_id: str               # like "PYO-0001"
    payout_date: date
    payments: list[CustomerPayment] = field(default_factory=list)
    fee_pct: Decimal = Decimal("0.029")   # 2.9% of each payment ...
    fee_fixed: Decimal = Decimal("0.30")  # ... plus 30 cents
    refunds: list = field(default_factory=list)       # card Refund documents
    chargebacks: list = field(default_factory=list)   # Chargeback documents
    entry_id: int | None = None

    @property
    def gross(self) -> Decimal:
        return sum((p.amount for p in self.payments), ZERO)

    @property
    def fees(self) -> Decimal:
        """Processing fee on each payment. Money that comes back after a won
        chargeback is not a new payment, so it carries no fee."""
        return sum((money(p.amount * self.fee_pct + self.fee_fixed) for p in self.payments
                    if not p.payment_id.startswith("CBW-")), ZERO)

    @property
    def deductions(self) -> Decimal:
        """Refunds and chargebacks (with their fees) taken out of this payout."""
        return (sum((r.amount for r in self.refunds), ZERO)
                + sum((c.amount + c.fee for c in self.chargebacks), ZERO))

    @property
    def net(self) -> Decimal:
        return self.gross - self.fees - self.deductions

    def to_journal(self, rules: PostingRules) -> JournalEntry:
        je = JournalEntry(self.payout_date, f"Card payout {self.payout_id} ({len(self.payments)} payments)",
                          source="AR", reference=self.payout_id)
        # If refunds and chargebacks are bigger than the payments, the
        # processor takes money from our bank instead of sending it.
        if self.net >= 0:
            je.debit(rules.cash, self.net)
        else:
            je.credit(rules.cash, -self.net)
        if self.fees:
            je.debit(rules.card_fees, self.fees, department="D100")
        clearing = self.gross - self.deductions
        if clearing >= 0:
            je.credit(rules.card_clearing, clearing)
        else:
            je.debit(rules.card_clearing, -clearing)
        return je


# ---------------------------------------------------------------- checkout
@dataclass
class Authorization:
    """At checkout the card is authorized: the bank holds the amount for a
    few days. No money moves, so nothing is posted. We capture it when we ship."""
    auth_id: str                 # like "AUTH-24000123"
    order_id: str
    auth_date: date
    amount: Decimal
    expires: date
    status: str = "authorized"   # authorized -> captured / voided / expired
    captured: Decimal = ZERO


# ---------------------------------------------------------------- gift cards and deposits
@dataclass
class GiftCard:
    card_id: str                 # like "GC-1001" (never the full printed number in reports)
    sold_date: date
    amount: Decimal
    redeemed: Decimal = ZERO
    status: str = "active"       # active -> used / expired

    @property
    def balance(self) -> Decimal:
        return self.amount - self.redeemed


@dataclass
class Deposit:
    """Money a customer paid before we shipped or invoiced (a liability),
    or money left over after a payment covered all open invoices."""
    deposit_id: str
    deposit_date: date
    customer: Customer
    amount: Decimal
    method: str = "ach"
    order_id: str = ""
    applied: Decimal = ZERO
    entry_id: int | None = None

    @property
    def balance(self) -> Decimal:
        return self.amount - self.applied


# ---------------------------------------------------------------- returns
@dataclass
class ReturnLine:
    order_line: int
    sku: str
    qty: int
    unit_price: Decimal
    unit_cost: Decimal
    tax: Decimal = ZERO
    condition: str = ""          # resaleable or damaged, set when it arrives


@dataclass
class ReturnAuthorization:
    rma_id: str                  # like "RMA-7001" (return merchandise authorization)
    rma_date: date
    order: SalesOrder
    invoice: SalesInvoice
    lines: list[ReturnLine] = field(default_factory=list)
    reason: str = ""             # wrong size, damaged, changed mind ...
    status: str = "authorized"   # authorized -> received -> credited
    received_date: date | None = None
    location: str = ""
    entry_id: int | None = None

    @property
    def merchandise(self) -> Decimal:
        return sum((money(l.unit_price * l.qty) for l in self.lines), ZERO)

    @property
    def tax(self) -> Decimal:
        return sum((l.tax for l in self.lines), ZERO)


@dataclass
class CreditMemo:
    credit_id: str               # like "CM-8001"
    credit_date: date
    invoice: SalesInvoice
    merchandise: Decimal
    tax: Decimal
    restocking_fee: Decimal = ZERO
    rma_id: str = ""
    reason: str = ""
    entry_id: int | None = None

    @property
    def total(self) -> Decimal:
        return self.merchandise + self.tax - self.restocking_fee


@dataclass
class Refund:
    refund_id: str               # like "RF-9001"
    refund_date: date
    invoice: SalesInvoice
    amount: Decimal
    method: str = "card"
    credit_id: str = ""
    payout_id: str = ""
    entry_id: int | None = None


@dataclass
class Chargeback:
    """A cardholder tells their bank they did not make or get what they paid
    for. The processor takes the money back at once, plus a fee."""
    chargeback_id: str           # like "CB-0001"
    chargeback_date: date
    payment: CustomerPayment
    amount: Decimal
    fee: Decimal = Decimal("15.00")
    reason: str = ""             # fraud, not received, not as described
    status: str = "open"         # open -> won / lost
    payout_id: str = ""
    entry_id: int | None = None


@dataclass
class WriteOff:
    writeoff_id: str
    writeoff_date: date
    invoice: SalesInvoice
    amount: Decimal
    reason: str = ""
    entry_id: int | None = None

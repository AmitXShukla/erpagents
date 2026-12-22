"""Pinecrest Outfitters in January 2026: one company, three modules, one ledger.

Book 3 built Pinecrest's selling side (order to cash). In this book the
same company also buys its stock from suppliers with the procure to pay
module from book 2. Both modules post into one general ledger from book 1.

`build_pinecrest()` replays January 2026 through the real module code:

- the ledger opens on 1 December 2025 with cash, stock and equipment, three
  wholesale invoices are billed in December and the month is closed;
- about 2,600 web orders and a few wholesale orders are placed, shipped,
  billed and paid (book 3's code);
- the card processor pays out every Monday;
- Pinecrest orders new stock from five suppliers, receives it, and the
  suppliers' invoices are matched and paid in two payment runs (book 2's code);
- rent, packaging, the carrier's bill and payroll are booked.

A few things are left for the agents in this book to find, just as a
real month leaves loose ends: a supplier invoice with a price that does
not match its purchase order, an invoice for goods that have not arrived,
a carrier bill that was entered twice under two spellings of its number,
and wholesale invoices that are past due.

Everything here is sample data made with fixed random seeds, so every
reader gets exactly the same company.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from erp_gl import Account, AccountType, JournalEntry, Ledger
from erp_o2c import Customer, OrderToCash
from erp_o2c.sample_data import (BUSINESS_UNIT, COMPANY, WHOLESALE_CUSTOMERS, catalog, opening_stock,
                                 pinecrest_chart, promotions, sample_orders, web_customers)
from erp_p2p import InvoiceLine, Item, PostingRules, ProcureToPay, Receipt, Supplier, SupplierInvoice

AS_OF = date(2026, 1, 31)        # the month we close
TODAY = date(2026, 2, 2)         # "today" in the book: the first working day of February

SUPPLIERS = [
    Supplier("SUP-0001", "Summit Shelter Co.", 30, city="Portland", state="OR",
             remit_to="ACH ****3108", category="Tents and packs"),
    Supplier("SUP-0002", "Northfork Down Works", 30, Decimal("0.02"), 10, city="Seattle", state="WA",
             remit_to="ACH ****7741", category="Insulation and sleeping"),
    Supplier("SUP-0003", "Cascade Rainwear", 30, city="Bellingham", state="WA",
             remit_to="ACH ****2290", category="Rain and snow"),
    Supplier("SUP-0004", "Granite Trail Footwear", 45, city="Salt Lake City", state="UT",
             remit_to="ACH ****5017", category="Footwear"),
    Supplier("SUP-0005", "Alpine Camp Kitchen", 30, city="Denver", state="CO",
             remit_to="ACH ****6630", category="Kitchen, lights, sun and bug"),
    Supplier("SUP-0006", "Front Range Box and Tape", 15, city="Aurora", state="CO",
             remit_to="ACH ****1184", category="Packaging"),
    Supplier("SUP-0007", "Westline Parcel", 15, city="Reno", state="NV",
             remit_to="ACH ****9052", category="Carrier"),
    Supplier("SUP-0008", "Arapahoe Industrial Properties", 10, city="Denver", state="CO",
             remit_to="ACH ****4475", category="Rent"),
]

# which supplier makes each product category
CATEGORY_SUPPLIER = {
    "Tents": "SUP-0001", "Packs": "SUP-0001",
    "Insulation": "SUP-0002", "Sleeping": "SUP-0002",
    "Rain Gear": "SUP-0003", "Snow": "SUP-0003",
    "Footwear": "SUP-0004",
    "Camp Kitchen": "SUP-0005", "Lights and Safety": "SUP-0005", "Sun and Bug": "SUP-0005",
}
APPAREL = {"Insulation", "Rain Gear", "Snow", "Footwear"}

EMPLOYEES = {
    "Dana Brooks": "Controller",
    "Luis Ortega": "Accounts payable clerk",
    "Priya Raman": "Accounts receivable and credit",
    "Sam Whitfield": "Buyer",
    "Grace Kim": "Chief financial officer",
}


# January 2026 budget, on each account's normal side (revenue as a positive number).
# Approved by Grace Kim (CFO) in December 2025. Sample data.
BUDGET_2026_01 = {
    "4000": 450000, "4010": 70000, "4100": 9000,
    "5000": 215000, "6000": 105600, "6100": 18500, "6200": 2400, "6300": 40000,
    "6510": 11500, "6600": 6000, "6620": 42000, "6630": 4000, "6730": 500,
}


def budget_frame() -> pd.DataFrame:
    """The monthly budget as a table: period, account, amount."""
    return pd.DataFrame([{"period": "2026-01", "account": a, "amount": float(v)}
                         for a, v in BUDGET_2026_01.items()])


@dataclass
class PinecrestERP:
    """Everything the agents can look at."""
    gl: Ledger
    o2c: OrderToCash
    p2p: ProcureToPay
    as_of: date = AS_OF
    today: date = TODAY
    notes: dict = field(default_factory=dict)
    budget: pd.DataFrame = field(default_factory=lambda: budget_frame())

    @property
    def company(self) -> str:
        return self.gl.company

    def summary(self) -> pd.DataFrame:
        """A short overview of the month, for a first look."""
        o, p = self.o2c, self.p2p
        rows = [
            ("Sales orders", len(o.orders)),
            ("Customer invoices", len(o.invoices)),
            ("Card payouts", len(o.payouts)),
            ("Purchase orders", len(p.pos)),
            ("Supplier invoices (vouchers)", len(p.invoices)),
            ("Supplier payments", len(p.payments)),
            ("Journal entries", len(self.gl.entries)),
        ]
        return pd.DataFrame(rows, columns=["item", "count"])


def merchandise_items() -> list[Item]:
    """The 42 products of book 3, as items that procure to pay can buy."""
    items = []
    for p in catalog():
        unspsc = "53000000" if p.category in APPAREL else "49000000"
        items.append(Item(p.sku, p.name, unspsc, standard_cost=p.unit_cost, category=p.category,
                          stocked=True, account="1300"))
    return items


def receive_merchandise(erp: PinecrestERP, receipt: Receipt) -> Receipt:
    """Receive stock from a supplier in both modules.

    Procure to pay posts the journal entry (Dr 1300 inventory, Cr 2010 GR/IR).
    Order to cash only needs to know the units are on the shelf at the PO
    line's location, so it adds them without posting a second entry.
    """
    erp.p2p.receive(receipt)
    for rl in receipt.lines:
        pl = receipt.po.line(rl.po_line)
        erp.o2c.receive_stock(pl.item_id, pl.location, int(rl.qty), unit_cost=pl.unit_price,
                              on=receipt.receipt_date, post=False)
    return receipt


# Two accounts this book adds to Pinecrest's chart (book 3's chart has no place for them).
EXTRA_ACCOUNTS = [
    ("1160", "Supplier Credits Receivable", AccountType.ASSET),   # money a supplier owes us back
    ("2110", "Accrued Expenses", AccountType.LIABILITY),          # costs used but not yet billed
]


def _open_books(opening: date) -> tuple[Ledger, OrderToCash, ProcureToPay]:
    chart = pinecrest_chart()
    for number, name, typ in EXTRA_ACCOUNTS:
        chart[number] = Account(number, name, typ)
    gl = Ledger(chart=chart, company=COMPANY, business_unit=BUSINESS_UNIT)
    o2c = OrderToCash(gl)
    for p in catalog():
        o2c.add_product(p)
    for c in WHOLESALE_CUSTOMERS:
        o2c.add_customer(c)
    for promo in promotions(opening.year + 1):
        o2c.add_promotion(promo)
    p2p = ProcureToPay(gl, rules=PostingRules(inventory="1300", supplies_expense="6630"))
    for s in SUPPLIERS:
        p2p.add_supplier(s)
    for it in merchandise_items():
        p2p.add_item(it)
    stock_value = Decimal("0")
    for r in opening_stock().itertuples():
        o2c.receive_stock(r.sku, r.location, r.qty, post=False)
        stock_value += o2c.products[r.sku].unit_cost * r.qty
    cash, equipment, depreciation = Decimal("1250000"), Decimal("450000"), Decimal("135000")
    capital = Decimal("1530020")
    retained = cash + stock_value + equipment - depreciation - capital
    gl.post(JournalEntry(opening, "Opening balances for the new ledger", source="GL",
                         reference="OPEN-2026")
            .debit("1000", cash).debit("1300", stock_value).debit("1500", equipment)
            .credit("1510", depreciation).credit("3000", capital).credit("3100", retained))
    return gl, o2c, p2p


def _december_receivables(erp: PinecrestERP) -> None:
    """Three wholesale invoices from December 2025 that are still open on 1 January."""
    o2c = erp.o2c
    december = [("SO-25009811", date(2025, 12, 1), "CUS-W006", {"TNT-1002": 10, "SLP-2001": 12, "LGT-9001": 30}),
                ("SO-25009877", date(2025, 12, 8), "CUS-W003", {"TNT-1001": 14, "PCK-3001": 12, "BOT-6001-9": 8}),
                ("SO-25009902", date(2025, 12, 12), "CUS-W001", {"DJK-5001-M": 20, "DJK-5001-L": 16})]
    for k, (oid, d, cid, items) in enumerate(december, start=1):
        order = o2c.new_order(oid, d, cid, items)
        o2c.place_order(order, "DEN")
        o2c.ship(f"SHP-25{k:04d}", oid, d + timedelta(days=1))
        o2c.invoice(f"INV-25{k:04d}", f"SHP-25{k:04d}", d + timedelta(days=1))
    erp.gl.close_period("2025-12")


def _purchase_orders(erp: PinecrestERP, seed: int) -> dict[date, list[Receipt]]:
    """Restock after the holidays: one purchase order per merchandise supplier,
    split 60/40 between Denver and Reno. Returns the receipts by arrival day."""
    p2p = erp.p2p
    rng = np.random.default_rng(seed)
    stock = opening_stock().groupby("sku").qty.sum()
    po_days = {"SUP-0001": 5, "SUP-0002": 6, "SUP-0003": 6, "SUP-0004": 7, "SUP-0005": 8}
    lead = {"SUP-0001": 12, "SUP-0002": 10, "SUP-0003": 11, "SUP-0004": 13, "SUP-0005": 7}
    arrivals: dict[date, list[Receipt]] = {}
    for k, sid in enumerate(po_days, start=1):
        po = p2p.create_po(f"PO-26{k:04d}", date(2026, 1, po_days[sid]), sid, buyer="Sam Whitfield")
        for p in catalog():
            if CATEGORY_SUPPLIER[p.category] != sid:
                continue
            qty = int(round(stock[p.sku] * rng.uniform(0.45, 0.7) / 5)) * 5 + 5
            den = int(round(qty * 0.6))
            po.add(p.sku, den, p.unit_cost, "1300", department="D300", location="DEN")
            po.add(p.sku, qty - den, p.unit_cost, "1300", department="D300", location="RNO")
        rc = Receipt(f"RCV-26{k:04d}", po.po_date + timedelta(days=lead[sid]), po)
        for pl in po.lines:
            # Cascade ships only the Denver lines; the Reno lines are still on the truck
            if sid == "SUP-0003" and pl.location == "RNO":
                continue
            rc.add(pl.line_no, pl.qty)
        arrivals.setdefault(rc.receipt_date, []).append(rc)
    erp.notes["lead_days"] = lead
    return arrivals


def _month(erp: PinecrestERP, start: date, end: date, seed: int, arrivals) -> None:
    """Day by day: receive stock, fill backorders, take and ship the day's orders, pay out cards."""
    o2c = erp.o2c
    headers, lines = sample_orders(start.isoformat(), end.isoformat(), seed=seed)
    n_web = int(headers.customer_id.str.extract(r"CUS-(\d+)")[0].dropna().astype(int).max() - 100000)
    for c in web_customers(n=max(n_web, 1), seed=7):
        o2c.add_customer(c)
    lines_by_order = {k: dict(zip(g.sku, g.qty)) for k, g in lines.groupby("order_id")}
    # Hood River's unpaid balance was written off in December 2025 (book 3), so it is on hold
    o2c.update_customer("CUS-W004", "Priya Raman", start, status="on_hold")
    headers = headers.sort_values(["order_ts", "order_id"])
    headers["day"] = headers.order_date.dt.date
    n = 0

    def ship_order(order_id, d, channel):
        nonlocal n
        n += 1
        if channel == "web":
            o2c.fulfill(order_id, d, None, n)
        else:
            o2c.ship(f"SHP-{n}", order_id, d + timedelta(days=1))
            o2c.invoice(f"INV-{n}", f"SHP-{n}", d + timedelta(days=1))

    day = start
    while day <= end:
        for rc in arrivals.get(day, []):
            receive_merchandise(erp, rc)
        if arrivals.get(day):
            for oid in sorted(set(o2c.backorders().order_id)):
                if o2c.reserve(oid, day):
                    ship_order(oid, day, o2c.orders[oid].channel)
        for h in headers[headers.day == day].itertuples():
            if h.customer_id not in o2c.customers:
                o2c.add_customer(Customer(h.customer_id, f"Web shopper {h.customer_id[-6:]}", "web",
                                          h.ship_to_state, email=f"{h.customer_id.lower()}@example.com"))
            if o2c.customers[h.customer_id].status != "active":
                continue
            order = o2c.new_order(h.order_id, day, h.customer_id, lines_by_order[h.order_id],
                                  promo_code=h.promo_code or "", ship_to_state=h.ship_to_state)
            o2c.place_order(order, h.ship_from)
            if order.status != "credit_hold" and any(l.qty_reserved for l in order.lines):
                ship_order(h.order_id, day, h.channel)
        if day.weekday() == 0 and day > start:   # the card processor pays out on Mondays
            o2c.payout(f"PYO-{day:%y%m%d}", day, captured_through=day - timedelta(days=1))
        day += timedelta(days=1)


def _wholesale_cash(erp: PinecrestERP) -> None:
    """Most wholesale shops pay on time; two do not (left for the collections agent)."""
    o2c = erp.o2c
    late = {"CUS-W003", "CUS-W006"}
    for inv in sorted(o2c.invoices.values(), key=lambda i: (i.invoice_date, i.invoice_id)):
        cust = o2c.customers[inv.customer.customer_id]
        if cust.channel != "wholesale" or cust.customer_id in late:
            continue
        pay_day = inv.invoice_date + timedelta(days=9 if cust.discount_days else 27)
        if pay_day <= AS_OF:
            o2c.receive_payment(f"RCPT-{inv.invoice_id}", pay_day, inv.invoice_id, method="ach")


def _supplier_invoices(erp: PinecrestERP) -> None:
    p2p = erp.p2p
    lead = erp.notes["lead_days"]
    for v, po in enumerate(sorted(p2p.pos.values(), key=lambda p: p.po_id), start=1):
        sid = po.supplier.supplier_id
        inv = SupplierInvoice(f"VCH-26{v:04d}", f"{sid[-1]}{4400 + v * 17}",
                              po.po_date + timedelta(days=lead[sid] + 3), po.supplier, po)
        for pl in po.lines:
            price = pl.unit_price
            if sid == "SUP-0002" and pl.line_no == 3:
                price = (pl.unit_price * Decimal("1.06")).quantize(Decimal("0.01"))   # 6% too high
            inv.add(pl.line_no, pl.qty, price)
        inv.freight = Decimal("185.00") if sid in ("SUP-0001", "SUP-0004") else Decimal("0")
        p2p.enter_invoice(inv)

    def non_po(vid, inv_no, d, sid, amount, account, dept):
        v_ = SupplierInvoice(vid, inv_no, d, p2p.suppliers[sid])
        v_.lines.append(InvoiceLine(None, Decimal(1), Decimal(amount), account=account, department=dept))
        return p2p.enter_invoice(v_)

    # rent, packaging, and the carrier's December bill, entered twice under two spellings
    non_po("VCH-260101", "AIP-2026-01", date(2026, 1, 1), "SUP-0008", "18500.00", "6100", "D900")
    non_po("VCH-260102", "WP-122025", date(2026, 1, 6), "SUP-0007", "41260.35", "6620", "D300")
    non_po("VCH-260103", "FRB-88412", date(2026, 1, 9), "SUP-0006", "3912.40", "6630", "D300")
    non_po("VCH-260104", "WP122025", date(2026, 1, 21), "SUP-0007", "41260.35", "6620", "D300")
    erp.notes["duplicate_pair"] = ("VCH-260102", "VCH-260104")
    p2p.payment_run("RUN-0116", date(2026, 1, 16), pay_through=date(2026, 1, 23))
    p2p.payment_run("RUN-0130", date(2026, 1, 30), pay_through=date(2026, 2, 6))


def _payroll_and_costs(erp: PinecrestERP) -> None:
    gl = erp.gl
    for d, ref in ((date(2026, 1, 15), "PAY-260115"), (date(2026, 1, 30), "PAY-260130")):
        gl.post(JournalEntry(d, "Payroll", source="PY", reference=ref)
                .debit("6000", Decimal("30840.00"), department="D300")
                .debit("6000", Decimal("21960.00"), department="D900")
                .credit("1000", Decimal("52800.00")))
    gl.post(JournalEntry(date(2026, 1, 12), "Online ads, January", source="GL", reference="ADS-2601")
            .debit("6300", Decimal("38400.00"), department="D500").credit("1000", Decimal("38400.00")))
    gl.post(JournalEntry(date(2026, 1, 20), "Software subscriptions", source="GL", reference="SW-2601")
            .debit("6600", Decimal("6250.00"), department="D900").credit("1000", Decimal("6250.00")))


def build_pinecrest(seed: int = 2026) -> PinecrestERP:
    """Pinecrest Outfitters at the end of January 2026 (takes a few seconds)."""
    gl, o2c, p2p = _open_books(date(2025, 12, 1))
    erp = PinecrestERP(gl, o2c, p2p)
    _december_receivables(erp)
    arrivals = _purchase_orders(erp, seed)
    _month(erp, date(2026, 1, 1), AS_OF, seed, arrivals)
    _wholesale_cash(erp)
    _supplier_invoices(erp)
    _payroll_and_costs(erp)
    return erp

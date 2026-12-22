"""The order to cash module: one object that keeps the documents, the
stock in each fulfillment center, and posts the money side of each step
into the general ledger from book 1.

Part 1 of the book uses the core: products, customers, orders, stock,
shipments, invoices, payments and payouts. Part 2 adds the rest of a
real order to cash cycle: carts and checkout, cancellations, carrier
costs, gift cards and deposits, chargebacks, returns and credit memos,
credit holds, cash application, write-offs, aging, sales tax and
customer statements.
"""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd

from erp_gl import JournalEntry, Ledger, money

from .accounts import PostingRules, extend_chart
from .cart import Cart
from .catalog import WEB, WHOLESALE, PriceList, Product, Promotion
from .documents import (DEPARTMENT, Authorization, Chargeback, CreditMemo, Customer, CustomerPayment,
                        Deposit, GiftCard, InvoiceLine, Payout, Refund, ReturnAuthorization, ReturnLine,
                        SalesInvoice, SalesOrder, Shipment, ShipmentLine, WriteOff, ZERO)
from .geo import carrier_rate, home_location
from .tax import line_tax

# Web orders: shipping is free from this merchandise amount, else a flat fee.
FREE_SHIPPING_FROM = Decimal("99.00")
FLAT_SHIPPING = Decimal("7.95")
AUTH_DAYS = 7                      # how long a card authorization holds the money
AGING_BUCKETS = ["Current", "1-30", "31-60", "61-90", "90+"]
# Share of each aging bucket we expect never to collect (used for the allowance).
ALLOWANCE_RATES = {"Current": 0.01, "1-30": 0.03, "31-60": 0.10, "61-90": 0.25, "90+": 0.50}


class CreditHoldError(PermissionError):
    """The order would take the customer over their credit limit."""


@dataclasses.dataclass
class ClearingOnly:
    """Stands in for an invoice on a card movement that is not a receivable
    (a gift card sale, money back from a won chargeback), so the processor
    payout can include it."""
    invoice_id: str
    invoice_date: date


class OrderToCash:
    def __init__(self, gl: Ledger, rules: PostingRules = PostingRules(),
                 locations: tuple[str, ...] = ("DEN", "RNO")):
        self.gl = gl
        self.gl.chart = extend_chart(gl.chart)   # add card clearing, sales tax and friends
        self.rules = rules
        self.locations = locations
        self.products: dict[str, Product] = {}
        self.customers: dict[str, Customer] = {}
        self.customer_log: list[dict] = []
        self.promotions: dict[str, Promotion] = {}
        self.carts: dict[str, Cart] = {}
        self.orders: dict[str, SalesOrder] = {}
        self.order_log: list[dict] = []
        self.authorizations: dict[str, Authorization] = {}
        self.shipments: dict[str, Shipment] = {}
        self.invoices: dict[str, SalesInvoice] = {}
        self.payments: dict[str, CustomerPayment] = {}
        self.payouts: dict[str, Payout] = {}
        self.gift_cards: dict[str, GiftCard] = {}
        self.deposits: dict[str, Deposit] = {}
        self.returns: dict[str, ReturnAuthorization] = {}
        self.credit_memos: dict[str, CreditMemo] = {}
        self.refunds: dict[str, Refund] = {}
        self.chargebacks: dict[str, Chargeback] = {}
        self.writeoffs: dict[str, WriteOff] = {}
        # perpetual inventory by (sku, location): units on the shelf and their total value
        self.stock: dict[tuple[str, str], dict[str, Decimal]] = {}
        # units promised to open orders but still on the shelf
        self.reserved: dict[tuple[str, str], int] = {}

    # ========================================================== master data
    def add_product(self, product: Product) -> Product:
        self.products[product.sku] = product
        return product

    def add_customer(self, customer: Customer) -> Customer:
        self.customers[customer.customer_id] = customer
        return customer

    def update_customer(self, customer_id: str, changed_by: str, on: date, **changes) -> Customer:
        """Change a customer and keep a log of every field that changed (who, when, old, new)."""
        old = self.customers[customer_id]
        new = dataclasses.replace(old, **changes)
        for f in changes:
            before, after = getattr(old, f), getattr(new, f)
            if before != after:
                self.customer_log.append({"customer_id": customer_id, "field": f, "old": str(before),
                                          "new": str(after), "changed_by": changed_by, "changed_on": on})
        self.customers[customer_id] = new
        for o in self.orders.values():        # open orders point to the latest record
            if o.customer.customer_id == customer_id and o.status not in ("shipped", "cancelled"):
                o.customer = new
        return new

    def add_promotion(self, promo: Promotion) -> Promotion:
        self.promotions[promo.code] = promo
        return promo

    def price_list(self, customer: Customer) -> PriceList:
        return WHOLESALE if customer.channel == "wholesale" else WEB

    # ========================================================== stock
    def _slot(self, sku: str, location: str) -> dict[str, Decimal]:
        return self.stock.setdefault((sku, location), {"qty": Decimal("0"), "value": ZERO})

    def receive_stock(self, sku: str, location: str, qty: int, unit_cost=None, on: date | None = None,
                      reference: str = "", post: bool = True) -> JournalEntry | None:
        """Goods arrive from a supplier (the procure to pay side, book 2).

        Dr inventory, Cr GR/IR. The supplier invoice later clears GR/IR.
        Use post=False for opening stock that is already in the opening balance.
        """
        product = self.products[sku]
        cost = money(unit_cost if unit_cost is not None else product.unit_cost)
        slot = self._slot(sku, location)
        slot["qty"] += qty
        slot["value"] += money(cost * qty)
        if not post:
            return None
        je = (JournalEntry(on or date.today(), f"Stock received {sku} x{qty} at {location}",
                           source="IN", reference=reference or f"RCV-{sku}")
              .debit(self.rules.inventory, money(cost * qty), location=location)
              .credit(self.rules.gr_ir, money(cost * qty), location=location))
        return self.gl.post(je)

    def on_hand(self, sku: str, location: str | None = None) -> int:
        if location:
            return int(self._slot(sku, location)["qty"])
        return int(sum(v["qty"] for (s, _), v in self.stock.items() if s == sku))

    def available(self, sku: str, location: str | None = None) -> int:
        """On hand minus what is already promised to open orders."""
        if location:
            return self.on_hand(sku, location) - self.reserved.get((sku, location), 0)
        return self.on_hand(sku) - sum(q for (s, _), q in self.reserved.items() if s == sku)

    def average_cost(self, sku: str, location: str) -> Decimal:
        slot = self._slot(sku, location)
        if slot["qty"] == 0:
            return self.products[sku].unit_cost
        return money(slot["value"] / slot["qty"])

    def inventory_frame(self) -> pd.DataFrame:
        rows = [{"sku": s, "location": loc, "on_hand": int(v["qty"]),
                 "reserved": self.reserved.get((s, loc), 0),
                 "available": int(v["qty"]) - self.reserved.get((s, loc), 0),
                 "value": float(v["value"])} for (s, loc), v in sorted(self.stock.items())]
        return pd.DataFrame(rows, columns=["sku", "location", "on_hand", "reserved", "available", "value"])

    # ========================================================== cart and checkout
    def new_cart(self, cart_id: str, created, customer_id: str = "", ship_to_state: str = "") -> Cart:
        cart = Cart(cart_id, pd.Timestamp(created).to_pydatetime(), customer_id, ship_to_state=ship_to_state)
        self.carts[cart_id] = cart
        return cart

    def cart_totals(self, cart: Cart, on: date, customer_id: str | None = None) -> dict:
        """What the shopper sees before paying: merchandise, discount, shipping, tax, total.
        Builds a throw-away order, so nothing is reserved and nothing is posted."""
        cid = customer_id or cart.customer_id
        order = self.new_order("PREVIEW", on, cid, dict(cart.items), cart.promo_code, cart.ship_to_state)
        exempt = order.customer.tax_exempt
        tax = sum((line_tax(l.amount, order.ship_to_state, self.products[l.sku].tax_code, l.unit_price, exempt)
                   for l in order.lines), ZERO)
        ship = self.shipping_charge(order)
        return {"merchandise": order.merchandise, "discount": order.discount, "shipping": ship,
                "tax": tax, "total": order.merchandise + ship + tax,
                "promo_applied": bool(order.promo_code)}

    def checkout(self, cart_id: str, order_id: str, on: date, customer_id: str | None = None,
                 location: str | None = None) -> SalesOrder:
        """Turn a cart into a sales order, reserve stock and authorize the card.

        Checking out the same cart twice returns the same order (a shopper who
        clicks "Pay" twice must not get two orders). This is called idempotency.
        """
        cart = self.carts[cart_id]
        if cart.status == "checked_out":
            return self.orders[cart.order_id]
        if not cart.items:
            raise ValueError(f"Cart {cart_id} is empty.")
        cid = customer_id or cart.customer_id
        if not cid:
            raise ValueError("Checkout needs a customer (a guest gets a customer record too).")
        cart.customer_id = cid
        totals = self.cart_totals(cart, on, cid)
        order = self.new_order(order_id, on, cid, dict(cart.items), cart.promo_code, cart.ship_to_state)
        loc = location or self.choose_location(order.lines, order.ship_to_state)
        self.place_order(order, loc)
        if order.payment_method == "card":
            self.authorizations[order_id] = Authorization(
                f"AUTH-{order_id[3:]}", order_id, on, totals["total"], on + timedelta(days=AUTH_DAYS))
        cart.status, cart.order_id = "checked_out", order_id
        return order

    # ========================================================== order
    def new_order(self, order_id: str, order_date: date, customer_id: str, items: dict[str, int],
                  promo_code: str = "", ship_to_state: str = "") -> SalesOrder:
        """Build an order with prices from the right price list and the promo code."""
        customer = self.customers[customer_id]
        plist = self.price_list(customer)
        promo = self.promotions.get(promo_code) if promo_code else None
        if promo and promo.channel != customer.channel:
            promo = None               # a web promo code does not work on a wholesale order
        order = SalesOrder(order_id, order_date, customer, ship_to_state, promo_code=promo_code if promo else "")
        for sku, qty in items.items():
            order.add(sku, qty, plist.price(self.products[sku]))
        # The minimum order is checked on the full price, before any discount.
        if promo and order.merchandise >= promo.min_order:
            for l in order.lines:
                if promo.applies(self.products[l.sku], order_date):
                    l.discount_pct = promo.pct_off
        elif promo:
            order.promo_code = ""      # below the minimum: the code does not apply
        if order.promo_code and order.discount == 0:
            order.promo_code = ""      # the code exists, but no line qualified on this date
        return order

    def preferred_location(self, state: str) -> str:
        return home_location(state)

    def choose_location(self, lines, ship_to_state: str) -> str:
        """Ship from the home fulfillment center if it can fill every line;
        otherwise from another center that can; otherwise from home (with a backorder)."""
        home = self.preferred_location(ship_to_state)
        others = [loc for loc in self.locations if loc != home]
        for loc in [home] + others:
            if all(self.available(l.sku, loc) >= l.qty for l in lines):
                return loc
        return home

    def _log(self, order_id: str, on: date, event: str, detail: str = "", by: str = "system"):
        self.order_log.append({"order_id": order_id, "on": on, "event": event, "detail": detail, "by": by})

    def credit_exposure(self, customer_id: str, as_of: date | None = None) -> Decimal:
        """Open receivables plus the value of open (unshipped) orders on credit terms."""
        as_of = as_of or date.max
        items = self.ar_open_items(as_of)
        open_ar = money(items[items.customer_id == customer_id].open_amount.sum()) if len(items) else ZERO
        open_orders = sum((money(l.unit_price * l.qty_open) for o in self.orders.values()
                           if o.customer.customer_id == customer_id and o.status != "cancelled"
                           and o.order_date <= as_of for l in o.lines), ZERO)
        return open_ar + open_orders

    def place_order(self, order: SalesOrder, location: str) -> SalesOrder:
        """Accept an order and reserve stock for it in one fulfillment center.

        Lines we cannot cover from available stock stay open as backorders.
        A customer on credit terms whose open balance plus this order goes
        over their credit limit is put on credit hold: nothing is reserved
        until someone releases the hold. A sales order moves no money, so
        nothing is posted to the ledger.
        """
        if order.order_id in self.orders:
            raise ValueError(f"Order {order.order_id} already exists.")
        # use the latest customer record (it may have changed since the order was built)
        order.customer = self.customers.get(order.customer.customer_id, order.customer)
        if order.customer.status != "active":
            raise PermissionError(f"Customer {order.customer.customer_id} is {order.customer.status}.")
        order.location = location
        cust = order.customer
        if cust.terms_days and cust.credit_limit > 0:
            exposure = self.credit_exposure(cust.customer_id, order.order_date) + order.merchandise
            if exposure > cust.credit_limit:
                order.status = "credit_hold"
                self.orders[order.order_id] = order
                self._log(order.order_id, order.order_date, "credit_hold",
                          f"exposure {exposure} over limit {cust.credit_limit}")
                return order
        self.orders[order.order_id] = order
        self._reserve_lines(order)
        self._log(order.order_id, order.order_date, "placed", f"at {location}")
        return order

    def _reserve_lines(self, order: SalesOrder) -> int:
        got = 0
        for l in order.lines:
            take = max(min(l.qty_backordered, self.available(l.sku, order.location)), 0)
            if take:
                l.qty_reserved += take
                self.reserved[(l.sku, order.location)] = self.reserved.get((l.sku, order.location), 0) + take
                got += take
        return got

    def release_credit_hold(self, order_id: str, released_by: str, on: date) -> SalesOrder:
        """A credit manager approves the order anyway; now we reserve stock."""
        order = self.orders[order_id]
        if order.status != "credit_hold":
            raise ValueError(f"Order {order_id} is not on credit hold.")
        order.status = "open"
        self._reserve_lines(order)
        self._log(order_id, on, "credit_released", by=released_by)
        return order

    def reserve(self, order_id: str, on: date | None = None) -> int:
        """Try again to reserve stock for backordered lines (for example after
        new stock arrived). Returns how many units were reserved."""
        order = self.orders[order_id]
        if order.status in ("cancelled", "shipped", "credit_hold"):
            return 0
        got = self._reserve_lines(order)
        if got:
            self._log(order_id, on or order.order_date, "reserved", f"{got} units")
        return got

    def cancel_order(self, order_id: str, on: date, reason: str = "", line_no: int | None = None,
                     qty: int | None = None, by: str = "system") -> SalesOrder:
        """Cancel the open quantity of one line, or of the whole order.

        Reserved stock goes back to available. Shipped units cannot be
        cancelled: they come back as a return. If nothing is left to ship,
        the card authorization is voided, so the shopper is never charged
        for the cancelled part.
        """
        order = self.orders[order_id]
        lines = [order.line(line_no)] if line_no else order.lines
        for l in lines:
            take = l.qty_open if qty is None else min(qty, l.qty_open)
            if take <= 0:
                continue
            # cancel the backordered part first, then release reserved units
            from_reserved = max(take - l.qty_backordered, 0)
            if from_reserved:
                l.qty_reserved -= from_reserved
                self.reserved[(l.sku, order.location)] -= from_reserved
            l.qty_cancelled += take
            self._log(order_id, on, "cancelled", f"line {l.line_no} x{take} {reason}".strip(), by)
        if all(l.qty_open == 0 for l in order.lines):
            order.status = "cancelled" if all(l.qty_shipped == 0 for l in order.lines) else "shipped"
            auth = self.authorizations.get(order_id)
            if auth and auth.status == "authorized":
                auth.status = "voided"
        return order

    def backorders(self) -> pd.DataFrame:
        rows = [{"order_id": o.order_id, "order_date": o.order_date, "customer_id": o.customer.customer_id,
                 "location": o.location, "line_no": l.line_no, "sku": l.sku, "qty": l.qty,
                 "qty_backordered": l.qty_backordered}
                for o in self.orders.values() if o.status not in ("cancelled", "credit_hold")
                for l in o.lines if l.qty_backordered > 0]
        return pd.DataFrame(rows, columns=["order_id", "order_date", "customer_id", "location", "line_no",
                                           "sku", "qty", "qty_backordered"])

    def shipping_charge(self, order: SalesOrder) -> Decimal:
        if order.channel == "wholesale":
            return ZERO          # wholesale prices include delivery
        return ZERO if order.merchandise >= FREE_SHIPPING_FROM else FLAT_SHIPPING

    # ========================================================== pick, pack and ship
    def bin_of(self, sku: str) -> str:
        """Where a SKU sits in the fulfillment center: aisle by category, shelf by style."""
        p = self.products[sku]
        aisle = sorted({x.category for x in self.products.values()}).index(p.category) + 1
        digits = "".join(ch for ch in p.style_id if ch.isdigit()) or "0"
        return f"A{aisle:02d}-S{int(digits) % 100:02d}-{p.size or 'X'}"

    def pick_list(self, location: str, on: date | None = None) -> pd.DataFrame:
        """Everything reserved and waiting to ship at one fulfillment center,
        sorted by bin so the picker walks each aisle once."""
        rows = []
        for o in self.orders.values():
            if o.location != location or o.status in ("cancelled", "credit_hold", "shipped"):
                continue
            if on and o.order_date > on:
                continue
            for l in o.lines:
                if l.qty_reserved > 0:
                    p = self.products[l.sku]
                    rows.append({"bin": self.bin_of(l.sku), "sku": l.sku, "name": p.name,
                                 "order_id": o.order_id, "line_no": l.line_no, "qty": l.qty_reserved,
                                 "weight_lb": float(p.weight_lb * l.qty_reserved)})
        df = pd.DataFrame(rows, columns=["bin", "sku", "name", "order_id", "line_no", "qty", "weight_lb"])
        return df.sort_values(["bin", "order_id"]).reset_index(drop=True)

    def ship(self, shipment_id: str, order_id: str, ship_date: date, location: str | None = None,
             carrier: str = "UPS Ground", tracking_no: str = "", post_carrier_cost: bool = False,
             carrier_cost=None) -> Shipment:
        """Ship everything that is reserved for the order. Posts Dr COGS, Cr inventory.

        The shipment also gets its weight and the carrier's price for the box
        (a sample rate card, see geo.py). With post_carrier_cost=True that
        price is posted too: Dr outbound shipping, Cr accounts payable.
        """
        order = self.orders[order_id]
        if order.status == "credit_hold":
            raise CreditHoldError(f"Order {order_id} is on credit hold.")
        location = location or order.location
        shp = Shipment(shipment_id, ship_date, order, location, carrier=carrier, tracking_no=tracking_no)
        for l in order.lines:
            qty = min(l.qty_reserved, self.on_hand(l.sku, location))
            if qty <= 0:
                continue
            cost = self.average_cost(l.sku, location)
            slot = self._slot(l.sku, location)
            slot["qty"] -= qty
            slot["value"] -= money(cost * qty)
            self.reserved[(l.sku, location)] -= qty
            l.qty_reserved -= qty
            l.qty_shipped += qty
            shp.lines.append(ShipmentLine(l.line_no, l.sku, qty, cost))
            shp.weight_lb += self.products[l.sku].weight_lb * qty
        if not shp.lines:
            raise ValueError(f"Nothing reserved to ship on {order_id}.")
        shp.entry_id = self.gl.post(shp.to_journal(self.rules)).entry_id
        shp.carrier_cost = money(carrier_cost) if carrier_cost is not None else \
            carrier_rate(shp.weight_lb, location, order.ship_to_state)
        if post_carrier_cost:
            je = (JournalEntry(ship_date, f"Carrier charge {shipment_id} ({carrier})", source="OM",
                               reference=shipment_id)
                  .debit(self.rules.shipping_expense, shp.carrier_cost, department="D300", location=location)
                  .credit("2000", shp.carrier_cost))
            shp.carrier_entry_id = self.gl.post(je).entry_id
        order.status = "shipped" if all(l.qty_open == 0 for l in order.lines) else "partially_shipped"
        self._log(order_id, ship_date, "shipped", f"{shipment_id} from {location}")
        self.shipments[shipment_id] = shp
        return shp

    # ========================================================== invoice
    def invoice(self, invoice_id: str, shipment_id: str, invoice_date: date | None = None) -> SalesInvoice:
        """Bill what was shipped. Posts Dr AR, Cr sales, shipping income and sales tax.

        Shipping is charged on the first invoice of an order only.
        """
        shp = self.shipments[shipment_id]
        order = shp.order
        inv = SalesInvoice(invoice_id, invoice_date or shp.ship_date, order, shp)
        exempt = order.customer.tax_exempt
        for sl in shp.lines:
            ol = order.line(sl.order_line)
            product = self.products[sl.sku]
            amount = money(ol.unit_price * sl.qty)
            tax = line_tax(amount, order.ship_to_state, product.tax_code, ol.unit_price, exempt)
            inv.lines.append(InvoiceLine(sl.order_line, sl.sku, sl.qty, ol.unit_price, tax))
        first = not any(i.order.order_id == order.order_id for i in self.invoices.values())
        inv.shipping = self.shipping_charge(order) if first else ZERO
        inv.entry_id = self.gl.post(inv.to_journal(self.rules)).entry_id
        self.invoices[invoice_id] = inv
        return inv

    def _set_status(self, inv: SalesInvoice):
        if inv.status == "written_off":
            return
        bal = inv.balance_due
        inv.status = "paid" if bal <= 0 else ("open" if bal == inv.total else "partially_paid")

    # ========================================================== payment
    def receive_payment(self, payment_id: str, payment_date: date, invoice_id: str,
                        amount=None, method: str = "card", gift_card_id: str = "") -> CustomerPayment:
        """Record money from a customer against one invoice.

        Card: Dr card clearing, Cr AR (the processor pays us later).
        ACH, check, wire: Dr cash, Cr AR. Gift card: Dr gift card liability, Cr AR.
        A wholesale customer who pays in full inside the discount window may
        take the early payment discount.
        """
        inv = self.invoices[invoice_id]
        if inv.status in ("paid", "written_off"):
            raise ValueError(f"Invoice {invoice_id} is already {inv.status}.")
        cust = inv.customer
        discount = ZERO
        if amount is None:
            if cust.discount_pct and (payment_date - inv.invoice_date).days <= cust.discount_days:
                discount = money(inv.merchandise * cust.discount_pct)
            amount = inv.balance_due - discount
        amount = money(amount)
        if amount + discount > inv.balance_due:
            raise ValueError(f"Payment {amount} is more than the {inv.balance_due} due on {invoice_id}.")
        pay = CustomerPayment(payment_id, payment_date, inv, amount, method, discount)
        if method == "gift_card":
            card = self.gift_cards[gift_card_id]
            if card.balance < amount:
                raise ValueError(f"Gift card {gift_card_id} has only {card.balance} left.")
            je = (JournalEntry(payment_date, f"Gift card {gift_card_id} used on {invoice_id}", source="AR",
                               reference=payment_id)
                  .debit(self.rules.gift_cards, amount).credit(self.rules.receivables, amount))
            pay.entry_id = self.gl.post(je).entry_id
            card.redeemed += amount
            card.status = "used" if card.balance == 0 else "active"
        else:
            pay.entry_id = self.gl.post(pay.to_journal(self.rules)).entry_id
        inv.amount_paid += amount + discount
        self._set_status(inv)
        self.payments[payment_id] = pay
        auth = self.authorizations.get(inv.order.order_id)
        if auth and method == "card":
            auth.captured += amount
            auth.status = "captured"
        return pay

    def fulfill(self, order_id: str, on: date, location: str | None = None, n: int = 0) -> SalesInvoice:
        """Web shortcut: ship, invoice and capture the card on the same day.
        n makes the document numbers: SHP-n, INV-n, PMT-n."""
        shp = self.ship(f"SHP-{n}", order_id, on, location)
        inv = self.invoice(f"INV-{n}", shp.shipment_id)
        self.receive_payment(f"PMT-{n}", on, inv.invoice_id, method="card")
        return inv

    # ========================================================== gift cards and deposits
    def sell_gift_card(self, card_id: str, on: date, amount, method: str = "card") -> GiftCard:
        """A gift card is not a sale yet: we owe goods later.
        Dr card clearing (or cash), Cr gift card liability."""
        amount = money(amount)
        card = GiftCard(card_id, on, amount)
        account = self.rules.card_clearing if method == "card" else self.rules.cash
        je = (JournalEntry(on, f"Gift card {card_id} sold", source="AR", reference=card_id)
              .debit(account, amount).credit(self.rules.gift_cards, amount))
        self.gl.post(je)
        if method == "card":   # the processor pays it out like any card payment
            self.payments[f"GCS-{card_id}"] = CustomerPayment(
                f"GCS-{card_id}", on, ClearingOnly(card_id, on), amount, "card")
        self.gift_cards[card_id] = card
        return card

    def take_deposit(self, deposit_id: str, on: date, customer_id: str, amount, method: str = "ach",
                     order_id: str = "") -> Deposit:
        """Money received before we ship or invoice: Dr cash, Cr customer deposits (a liability)."""
        dep = Deposit(deposit_id, on, self.customers[customer_id], money(amount), method, order_id)
        account = self.rules.card_clearing if method == "card" else self.rules.cash
        je = (JournalEntry(on, f"Customer deposit {deposit_id}", source="AR", reference=deposit_id)
              .debit(account, dep.amount).credit(self.rules.customer_deposits, dep.amount))
        dep.entry_id = self.gl.post(je).entry_id
        self.deposits[deposit_id] = dep
        return dep

    def apply_deposit(self, deposit_id: str, invoice_id: str, on: date, amount=None) -> Decimal:
        """Use a deposit to pay an invoice: Dr customer deposits, Cr AR."""
        dep, inv = self.deposits[deposit_id], self.invoices[invoice_id]
        amt = money(min(dep.balance, inv.balance_due) if amount is None else amount)
        if amt <= 0 or amt > dep.balance or amt > inv.balance_due:
            raise ValueError("Nothing to apply, or more than the deposit or the invoice.")
        je = (JournalEntry(on, f"Deposit {deposit_id} applied to {invoice_id}", source="AR",
                           reference=deposit_id)
              .debit(self.rules.customer_deposits, amt).credit(self.rules.receivables, amt))
        entry = self.gl.post(je)
        dep.applied += amt
        inv.amount_paid += amt
        self._set_status(inv)
        pid = f"{deposit_id}>{invoice_id}"
        self.payments[pid] = CustomerPayment(pid, on, inv, amt, "deposit", entry_id=entry.entry_id)
        return amt

    # ========================================================== payouts and chargebacks
    def payout(self, payout_id: str, payout_date: date, captured_through: date | None = None) -> Payout:
        """Collect every card payment not yet paid out (captured on or before
        captured_through) into one processor payout, minus card refunds and
        chargebacks since the last payout. Posts Dr cash, Dr fees, Cr clearing."""
        cutoff = captured_through or payout_date
        pays = [p for p in self.payments.values()
                if p.method == "card" and not p.payout_id and p.payment_date <= cutoff]
        refs = [r for r in self.refunds.values()
                if r.method == "card" and not r.payout_id and r.refund_date <= cutoff]
        cbs = [c for c in self.chargebacks.values() if not c.payout_id and c.chargeback_date <= cutoff]
        if not (pays or refs or cbs):
            raise ValueError("No card payments waiting for a payout.")
        po = Payout(payout_id, payout_date, pays, refunds=refs, chargebacks=cbs)
        po.entry_id = self.gl.post(po.to_journal(self.rules)).entry_id
        for d in pays + refs + cbs:
            d.payout_id = payout_id
        self.payouts[payout_id] = po
        return po

    def chargeback(self, chargeback_id: str, on: date, payment_id: str, reason: str = "fraud",
                   amount=None, fee="15.00") -> Chargeback:
        """The processor takes a card payment back, plus a fee: Dr chargeback losses, Cr card clearing.
        If we later win the dispute, resolve_chargeback() gives the amount (not the fee) back."""
        pay = self.payments[payment_id]
        cb = Chargeback(chargeback_id, on, pay, money(amount if amount is not None else pay.amount),
                        money(fee), reason)
        je = (JournalEntry(on, f"Chargeback {chargeback_id} on {payment_id} ({reason})", source="AR",
                           reference=chargeback_id)
              .debit(self.rules.chargebacks, cb.amount + cb.fee, department="D100")
              .credit(self.rules.card_clearing, cb.amount + cb.fee))
        cb.entry_id = self.gl.post(je).entry_id
        self.chargebacks[chargeback_id] = cb
        return cb

    def resolve_chargeback(self, chargeback_id: str, on: date, won: bool) -> Chargeback:
        cb = self.chargebacks[chargeback_id]
        if cb.status != "open":
            raise ValueError(f"Chargeback {chargeback_id} is already {cb.status}.")
        cb.status = "won" if won else "lost"
        if won:   # the money comes back in a later payout
            je = (JournalEntry(on, f"Chargeback {chargeback_id} won", source="AR", reference=chargeback_id)
                  .debit(self.rules.card_clearing, cb.amount)
                  .credit(self.rules.chargebacks, cb.amount, department="D100"))
            self.gl.post(je)
            back = CustomerPayment(f"CBW-{chargeback_id}", on, ClearingOnly(chargeback_id, on), cb.amount, "card")
            self.payments[back.payment_id] = back
        return cb

    # ========================================================== returns
    def authorize_return(self, rma_id: str, on: date, invoice_id: str, lines: dict[int, int],
                         reason: str = "") -> ReturnAuthorization:
        """Agree to take goods back. lines maps order line number -> quantity.
        Nothing is posted until the goods arrive."""
        inv = self.invoices[invoice_id]
        rma = ReturnAuthorization(rma_id, on, inv.order, inv, reason=reason)
        for line_no, qty in lines.items():
            il = next(l for l in inv.lines if l.order_line == line_no)
            already = sum(rl.qty for r in self.returns.values() if r.invoice is inv
                          for rl in r.lines if rl.order_line == line_no)
            if qty > il.qty - already:
                raise ValueError(f"Line {line_no}: only {il.qty - already} can still be returned.")
            sl = next(l for l in inv.shipment.lines if l.order_line == line_no)
            tax = money(il.tax * qty / il.qty) if il.qty else ZERO
            rma.lines.append(ReturnLine(line_no, il.sku, qty, il.unit_price, sl.unit_cost, tax))
        self.returns[rma_id] = rma
        return rma

    def receive_return(self, rma_id: str, on: date, location: str | None = None,
                       condition: str = "resaleable") -> ReturnAuthorization:
        """Goods are back. Resaleable units go back on the shelf (Dr inventory);
        damaged ones are written off (Dr shrinkage). Either way Cr cost of goods sold."""
        rma = self.returns[rma_id]
        if rma.status != "authorized":
            raise ValueError(f"Return {rma_id} is already {rma.status}.")
        loc = location or rma.invoice.shipment.location
        je = JournalEntry(on, f"Return received {rma_id} ({condition})", source="OM", reference=rma_id)
        cost = ZERO
        for l in rma.lines:
            l.condition = condition
            value = money(l.unit_cost * l.qty)
            cost += value
            if condition == "resaleable":
                slot = self._slot(l.sku, loc)
                slot["qty"] += l.qty
                slot["value"] += value
        debit = self.rules.inventory if condition == "resaleable" else self.rules.shrinkage
        je.debit(debit, cost, location=loc)
        je.credit(self.rules.cogs, cost, department=DEPARTMENT[rma.order.channel], location=loc)
        rma.entry_id = self.gl.post(je).entry_id
        rma.status, rma.received_date, rma.location = "received", on, loc
        return rma

    def credit_memo(self, credit_id: str, rma_id: str, on: date, restocking_fee_pct=0,
                    reason: str = "") -> CreditMemo:
        """Reduce what the customer owes for returned goods.
        Dr sales returns, Dr sales tax payable, Cr AR (less any restocking fee).
        Shipping is not credited back."""
        rma = self.returns[rma_id]
        if rma.status != "received":
            raise ValueError(f"Return {rma_id} must be received before it is credited.")
        fee = money(rma.merchandise * Decimal(str(restocking_fee_pct)))
        cm = CreditMemo(credit_id, on, rma.invoice, rma.merchandise, rma.tax, fee, rma_id,
                        reason or rma.reason)
        dept = DEPARTMENT[rma.order.channel]
        je = JournalEntry(on, f"Credit memo {credit_id} for {rma.invoice.invoice_id}", source="AR",
                          reference=credit_id)
        je.debit(self.rules.returns, cm.merchandise - fee, department=dept)
        if cm.tax:
            je.debit(self.rules.sales_tax, cm.tax, memo=f"state {rma.order.ship_to_state}")
        je.credit(self.rules.receivables, cm.total)
        cm.entry_id = self.gl.post(je).entry_id
        rma.invoice.amount_credited += cm.total
        self._set_status(rma.invoice)
        rma.status = "credited"
        self.credit_memos[credit_id] = cm
        return cm

    def refund(self, refund_id: str, on: date, invoice_id: str, amount=None, method: str = "card",
               credit_id: str = "") -> Refund:
        """Send money back for a credit balance on an invoice.
        Card: Dr AR, Cr card clearing (taken out of the next payout). Other: Cr cash."""
        inv = self.invoices[invoice_id]
        owed = -inv.balance_due
        amt = money(owed if amount is None else amount)
        if amt <= 0 or amt > owed:
            raise ValueError(f"Invoice {invoice_id} has a credit of {max(owed, ZERO)}, cannot refund {amt}.")
        account = self.rules.card_clearing if method == "card" else self.rules.cash
        rf = Refund(refund_id, on, inv, amt, method, credit_id)
        je = (JournalEntry(on, f"Refund {refund_id} on {invoice_id}", source="AR", reference=refund_id)
              .debit(self.rules.receivables, amt).credit(account, amt))
        rf.entry_id = self.gl.post(je).entry_id
        inv.amount_refunded += amt
        self._set_status(inv)
        self.refunds[refund_id] = rf
        return rf

    # ========================================================== collections
    def apply_cash(self, receipt_id: str, on: date, customer_id: str, amount, method: str = "ach",
                   invoice_ids: list[str] | None = None) -> list[CustomerPayment]:
        """Apply one bank receipt to several invoices of one customer.

        The money goes to the listed invoices, or to the oldest open invoices
        first. Anything left over becomes a deposit (unapplied cash) that can
        be used on a later invoice. No early payment discounts here.
        """
        left = money(amount)
        if invoice_ids is None:
            invs = sorted((i for i in self.invoices.values()
                           if i.customer.customer_id == customer_id and i.balance_due > 0
                           and i.status != "written_off" and i.invoice_date <= on),
                          key=lambda i: (i.invoice_date, i.invoice_id))
        else:
            invs = [self.invoices[i] for i in invoice_ids]
        out = []
        for n, inv in enumerate(invs, 1):
            if left <= 0:
                break
            pay = min(left, inv.balance_due)
            out.append(self.receive_payment(f"{receipt_id}-{n}", on, inv.invoice_id, pay, method))
            left -= pay
        if left > 0:
            self.take_deposit(f"{receipt_id}-UNAPPLIED", on, customer_id, left, method)
        return out

    def dunning_list(self, as_of: date) -> pd.DataFrame:
        """Overdue invoices with the reminder each should get today."""
        items = self.ar_open_items(as_of)
        items = items[(items.days_overdue > 0) & (items.open_amount > 0)].copy()

        def level(d):
            return "1 friendly reminder" if d <= 30 else ("2 second notice" if d <= 60 else "3 final notice, hold")
        items["dunning_level"] = items.days_overdue.map(level)
        return items.sort_values("days_overdue", ascending=False).reset_index(drop=True)

    def write_off(self, writeoff_id: str, invoice_id: str, on: date, reason: str = "") -> WriteOff:
        """Give up on an invoice: Dr allowance for doubtful accounts, Cr AR.
        The expense was already booked when we built the allowance."""
        inv = self.invoices[invoice_id]
        amt = inv.balance_due
        if amt <= 0:
            raise ValueError(f"Invoice {invoice_id} has nothing left to write off.")
        wo = WriteOff(writeoff_id, on, inv, amt, reason)
        je = (JournalEntry(on, f"Write-off {writeoff_id} of {invoice_id}", source="AR", reference=writeoff_id)
              .debit(self.rules.allowance, amt).credit(self.rules.receivables, amt))
        wo.entry_id = self.gl.post(je).entry_id
        inv.amount_paid += amt
        inv.status = "written_off"
        self.writeoffs[writeoff_id] = wo
        return wo

    def allowance_needed(self, as_of: date, rates: dict | None = None) -> Decimal:
        """Expected uncollectible amount: each aging bucket times its loss rate."""
        rates = rates or ALLOWANCE_RATES
        aging = self.aging_report(as_of)
        if aging.empty:
            return ZERO
        return money(sum(aging[b].clip(lower=0).sum() * rates[b] for b in AGING_BUCKETS))

    def book_allowance(self, on: date, target=None) -> JournalEntry | None:
        """Top up (or release) the allowance to the target: Dr bad debt expense, Cr allowance."""
        target = money(target if target is not None else self.allowance_needed(on))
        current = -self.gl.balance(self.rules.allowance, on)     # a credit balance, shown positive
        change = target - current
        if change == 0:
            return None
        je = JournalEntry(on, f"Allowance for doubtful accounts to {target}", source="AR", reference="ALLOW")
        if change > 0:
            je.debit(self.rules.bad_debt, change, department="D900").credit(self.rules.allowance, change)
        else:
            je.debit(self.rules.allowance, -change).credit(self.rules.bad_debt, -change, department="D900")
        return self.gl.post(je)

    # ========================================================== receivables reports
    def ar_open_items(self, as_of: date) -> pd.DataFrame:
        """Invoices with a balance on a date, with days past due (for the aging report).
        A negative open amount is a credit we owe the customer (for example after a return)."""
        moved: dict[str, Decimal] = {}

        def add(inv_id, amt):
            moved[inv_id] = moved.get(inv_id, ZERO) + amt
        for p in self.payments.values():
            if p.payment_date <= as_of and not isinstance(p.invoice, ClearingOnly):
                add(p.invoice.invoice_id, p.amount + p.discount)
        for c in self.credit_memos.values():
            if c.credit_date <= as_of:
                add(c.invoice.invoice_id, c.total)
        for r in self.refunds.values():
            if r.refund_date <= as_of:
                add(r.invoice.invoice_id, -r.amount)
        for w in self.writeoffs.values():
            if w.writeoff_date <= as_of:
                add(w.invoice.invoice_id, w.amount)
        rows = []
        for inv in self.invoices.values():
            if inv.invoice_date > as_of:
                continue
            open_amt = inv.total - moved.get(inv.invoice_id, ZERO)
            if open_amt == 0:
                continue
            rows.append({"invoice_id": inv.invoice_id, "customer_id": inv.customer.customer_id,
                         "customer": inv.customer.name, "channel": inv.order.channel,
                         "invoice_date": inv.invoice_date, "due_date": inv.due_date,
                         "open_amount": float(open_amt),
                         "days_overdue": (as_of - inv.due_date).days})
        return pd.DataFrame(rows, columns=["invoice_id", "customer_id", "customer", "channel", "invoice_date",
                                           "due_date", "open_amount", "days_overdue"])

    def aging_report(self, as_of: date) -> pd.DataFrame:
        """Open amounts per customer in the usual buckets: not yet due (Current),
        1-30, 31-60, 61-90 and more than 90 days past due."""
        items = self.ar_open_items(as_of)
        if items.empty:
            return pd.DataFrame(columns=["customer_id", "customer"] + AGING_BUCKETS + ["total"])
        bins = [-100_000, 0, 30, 60, 90, 100_000]
        items["bucket"] = pd.cut(items.days_overdue, bins=bins, labels=AGING_BUCKETS)
        out = items.pivot_table(index=["customer_id", "customer"], columns="bucket", values="open_amount",
                                aggfunc="sum", fill_value=0.0, observed=False)
        out = out.reindex(columns=AGING_BUCKETS, fill_value=0.0)
        out.columns = list(out.columns)
        out["total"] = out.sum(axis=1)
        return out.reset_index().round(2)

    def dso(self, as_of: date, days: int = 90, channel: str | None = None) -> float:
        """Days sales outstanding: open AR / sales billed in the last `days` days x days."""
        items = self.ar_open_items(as_of)
        sales = [i.total for i in self.invoices.values()
                 if as_of - timedelta(days=days) < i.invoice_date <= as_of
                 and (channel is None or i.order.channel == channel)]
        if channel:
            items = items[items.channel == channel]
        total_sales = float(sum(sales, ZERO))
        return round(items.open_amount.sum() / total_sales * days, 1) if total_sales else 0.0

    def sales_tax_report(self, start: date, end: date) -> pd.DataFrame:
        """For each state: taxable and exempt sales, tax charged, tax credited on returns, net tax."""
        rows = []
        for inv in self.invoices.values():
            if start <= inv.invoice_date <= end:
                for l in inv.lines:
                    rows.append({"state": inv.order.ship_to_state,
                                 "taxable": float(l.amount) if l.tax else 0.0,
                                 "exempt": 0.0 if l.tax else float(l.amount),
                                 "tax_charged": float(l.tax), "tax_credited": 0.0})
        for cm in self.credit_memos.values():
            if start <= cm.credit_date <= end:
                rows.append({"state": cm.invoice.order.ship_to_state, "taxable": 0.0, "exempt": 0.0,
                             "tax_charged": 0.0, "tax_credited": float(cm.tax)})
        df = pd.DataFrame(rows, columns=["state", "taxable", "exempt", "tax_charged", "tax_credited"])
        out = df.groupby("state", as_index=False).sum()
        out["net_tax"] = out.tax_charged - out.tax_credited
        return out.round(2).sort_values("net_tax", ascending=False).reset_index(drop=True)

    def remit_sales_tax(self, remit_id: str, on: date, state: str, amount, period: str = "") -> JournalEntry:
        """Pay the tax we collected to a state: Dr sales tax payable, Cr cash."""
        amt = money(amount)
        je = (JournalEntry(on, f"Sales tax paid to {state} {period}".strip(), source="AP", reference=remit_id)
              .debit(self.rules.sales_tax, amt, memo=f"state {state}").credit(self.rules.cash, amt))
        return self.gl.post(je)

    def customer_statement(self, customer_id: str, start: date, end: date) -> pd.DataFrame:
        """Everything that changed what one customer owes, with a running balance."""
        ev = []
        for i in self.invoices.values():
            if i.customer.customer_id == customer_id:
                ev.append((i.invoice_date, "invoice", i.invoice_id, float(i.total)))
        for p in self.payments.values():
            if not isinstance(p.invoice, ClearingOnly) and p.invoice.customer.customer_id == customer_id:
                ev.append((p.payment_date, f"payment ({p.method})", p.payment_id, -float(p.amount)))
                if p.discount:
                    ev.append((p.payment_date, "early payment discount", p.payment_id, -float(p.discount)))
        for c in self.credit_memos.values():
            if c.invoice.customer.customer_id == customer_id:
                ev.append((c.credit_date, "credit memo", c.credit_id, -float(c.total)))
        for r in self.refunds.values():
            if r.invoice.customer.customer_id == customer_id:
                ev.append((r.refund_date, "refund", r.refund_id, float(r.amount)))
        for w in self.writeoffs.values():
            if w.invoice.customer.customer_id == customer_id:
                ev.append((w.writeoff_date, "write-off", w.writeoff_id, -float(w.amount)))
        df = pd.DataFrame(sorted(ev), columns=["date", "type", "document", "amount"])
        opening = round(float(df[df.date < start].amount.sum()), 2)
        df = df[(df.date >= start) & (df.date <= end)].reset_index(drop=True)
        top = pd.DataFrame([{"date": start, "type": "opening balance", "document": "", "amount": opening}])
        df = pd.concat([top, df], ignore_index=True)
        df["balance"] = df.amount.cumsum().round(2)
        return df

    def reconcile(self, as_of: date) -> dict:
        """The AR sub-ledger (open invoices) must equal the AR control account."""
        sub = money(self.ar_open_items(as_of).open_amount.sum())
        gl = self.gl.balance(self.rules.receivables, as_of)
        return {"subledger": sub, "general_ledger": gl, "difference": sub - gl}

"""The procure to pay module: one object that keeps the documents and
posts the money side of each step into the general ledger from book 1.
"""

from __future__ import annotations

import dataclasses
from datetime import date
from decimal import Decimal

import pandas as pd

from erp_gl import JournalEntry, Ledger, money

from .accounts import PostingRules, extend_chart
from .documents import (MaterialServiceRequest, Payment, PurchaseOrder, Receipt, Requisition,
                        Supplier, SupplierInvoice, ZERO)
from .items import Item
from .matching import Tolerance, match_invoice

# How much each role may approve on one requisition. Real ERPs keep this
# in an approval rules table, often by department as well as by role.
APPROVAL_LIMITS = {
    "manager": Decimal("5000"),
    "director": Decimal("50000"),
    "cfo": Decimal("1000000000"),
}

# Changing any of these supplier fields is a classic fraud pattern, so the
# supplier goes on hold until a second person checks the change.
SENSITIVE_SUPPLIER_FIELDS = {"remit_to", "tax_id", "name"}


class DuplicateInvoiceError(ValueError):
    """The same supplier invoice number was entered twice."""


class ProcureToPay:
    def __init__(self, gl: Ledger, rules: PostingRules = PostingRules(),
                 tolerance: Tolerance = Tolerance()):
        self.gl = gl
        self.gl.chart = extend_chart(gl.chart)   # add GR/IR and friends to the same chart
        self.rules = rules
        self.tolerance = tolerance
        self.items: dict[str, Item] = {}
        self.suppliers: dict[str, Supplier] = {}
        self.supplier_log: list[dict] = []
        self.requisitions: dict[str, Requisition] = {}
        self.msrs: dict[str, MaterialServiceRequest] = {}
        self.pos: dict[str, PurchaseOrder] = {}
        self.po_log: list[dict] = []
        self.receipts: dict[str, Receipt] = {}
        self.invoices: dict[str, SupplierInvoice] = {}
        self.payments: dict[str, Payment] = {}
        # perpetual inventory: quantity and total value of each stocked item
        self.stock: dict[str, dict[str, Decimal]] = {}

    # ---------------------------------------------------------- master data
    def add_item(self, item: Item) -> Item:
        self.items[item.item_id] = item
        return item

    def add_supplier(self, s: Supplier) -> Supplier:
        self.suppliers[s.supplier_id] = s
        return s

    def update_supplier(self, supplier_id: str, changed_by: str, on: date, **changes) -> Supplier:
        """Change supplier fields and keep a log of who changed what.
        A change to a sensitive field (bank details, tax id, name) puts the
        supplier on hold until someone else releases it."""
        old = self.suppliers[supplier_id]
        for field, new in changes.items():
            self.supplier_log.append({"date": on, "supplier_id": supplier_id, "field": field,
                                      "old": getattr(old, field), "new": new,
                                      "changed_by": changed_by})
        if SENSITIVE_SUPPLIER_FIELDS & changes.keys():
            changes["status"] = "on_hold"
        new_supplier = dataclasses.replace(old, **changes)
        self.suppliers[supplier_id] = new_supplier
        self._refresh_supplier(new_supplier)
        return new_supplier

    def release_supplier(self, supplier_id: str, released_by: str, on: date) -> Supplier:
        """Take a supplier off hold. It must be a different person from the
        one who made the last change (segregation of duties)."""
        last = [r for r in self.supplier_log
                if r["supplier_id"] == supplier_id and r["field"] != "status"]
        if last and last[-1]["changed_by"] == released_by:
            raise PermissionError("The person who changed the supplier cannot release the hold.")
        return self.update_supplier(supplier_id, released_by, on, status="active")

    def _refresh_supplier(self, s: Supplier) -> None:
        """Open documents point to the newest version of the supplier."""
        for doc in list(self.pos.values()) + list(self.invoices.values()):
            if doc.supplier.supplier_id == s.supplier_id:
                doc.supplier = s

    # ---------------------------------------------------------- requisition
    def requisition_value(self, req: Requisition) -> Decimal:
        return money(sum((l.qty * self.items[l.item_id].standard_cost for l in req.lines), ZERO))

    def submit(self, req: Requisition) -> Requisition:
        for l in req.lines:
            if l.item_id not in self.items:
                raise KeyError(f"Unknown item {l.item_id}")
        req.status = "submitted"
        self.requisitions[req.req_id] = req
        return req

    def approve(self, req_id: str, approver: str, role: str | None = None) -> Requisition:
        """Approve a requisition. With a role, the value must be within that
        role's limit in APPROVAL_LIMITS."""
        req = self.requisitions[req_id]
        if approver == req.requester:
            raise PermissionError("Nobody may approve their own requisition.")
        if role is not None:
            value = self.requisition_value(req)
            if value > APPROVAL_LIMITS[role]:
                raise PermissionError(
                    f"{req_id} is worth {value:,}; a {role} may approve up to {APPROVAL_LIMITS[role]:,}.")
        req.status, req.approved_by = "approved", approver
        return req

    def reject(self, req_id: str, approver: str) -> Requisition:
        req = self.requisitions[req_id]
        req.status, req.approved_by = "rejected", approver
        return req

    # ---------------------------------------------------------- inventory
    def inventory_account(self, item: Item) -> str:
        """The asset account that holds a stocked item (1220 unless the item says otherwise)."""
        return item.account if item.account and item.stocked else self.rules.inventory

    def expense_account(self, item: Item) -> str:
        return item.expense_account or self.rules.supplies_expense

    def on_hand(self, item_id: str) -> Decimal:
        return self.stock.get(item_id, {}).get("qty", ZERO)

    def average_cost(self, item_id: str) -> Decimal:
        s = self.stock.get(item_id)
        if not s or s["qty"] == 0:
            return self.items[item_id].standard_cost
        return money(s["value"] / s["qty"])

    def _add_stock(self, item_id: str, qty: Decimal, value: Decimal) -> None:
        s = self.stock.setdefault(item_id, {"qty": ZERO, "value": ZERO})
        s["qty"] += qty
        s["value"] += value

    def issue(self, msr: MaterialServiceRequest) -> MaterialServiceRequest:
        """Issue stocked items to a department at average cost:
        Dr the item's expense account, Cr inventory."""
        for l in msr.lines:
            if not self.items[l.item_id].stocked:
                raise ValueError(f"{l.item_id} is not a stocked item.")
            if l.qty > self.on_hand(l.item_id):
                raise ValueError(f"{l.item_id}: asked for {l.qty}, only {self.on_hand(l.item_id)} on hand.")
        e = JournalEntry(msr.msr_date, f"MSR {msr.msr_id} to {msr.department} at {msr.to_location}",
                         source="IN", reference=msr.msr_id)
        moves = []
        for l in msr.lines:
            item = self.items[l.item_id]
            value = money(l.qty * self.average_cost(l.item_id))
            e.debit(self.expense_account(item), value, department=msr.department,
                    location=msr.to_location, memo=f"{l.item_id} x {l.qty}")
            e.credit(self.inventory_account(item), value, location=msr.from_location,
                     memo=f"{l.item_id} x {l.qty}")
            moves.append((l.item_id, l.qty, value))
        entry = self.gl.post(e)
        for item_id, qty, value in moves:
            self._add_stock(item_id, -qty, -value)
        msr.entry_id, msr.status = entry.entry_id, "issued"
        self.msrs[msr.msr_id] = msr
        return msr

    # ---------------------------------------------------------- purchase order
    def account_for(self, item: Item) -> str:
        """Stocked items go to inventory, others straight to expense,
        unless the item names its own account (equipment goes to an asset)."""
        if item.account:
            return item.account
        return self.rules.inventory if item.stocked else self.expense_account(item)

    def create_po(self, po_id: str, po_date: date, supplier_id: str,
                  req: Requisition | None = None, prices: dict[str, Decimal] | None = None,
                  buyer: str = "") -> PurchaseOrder:
        supplier = self.suppliers[supplier_id]
        if supplier.status != "active":
            raise ValueError(f"Supplier {supplier_id} is {supplier.status}.")
        po = PurchaseOrder(po_id, po_date, supplier, buyer=buyer)
        if req is not None:
            if req.status != "approved":
                raise ValueError(f"Requisition {req.req_id} is {req.status}, not approved.")
            for l in req.lines:
                item = self.items[l.item_id]
                price = (prices or {}).get(l.item_id, item.standard_cost)
                po.add(l.item_id, l.qty, price, self.account_for(item),
                       req.department, req.location)
            po.req_id = req.req_id
            req.status = "ordered"
        self.pos[po_id] = po
        return po

    def change_po(self, po_id: str, line_no: int, changed_by: str, on: date,
                  qty=None, unit_price=None) -> PurchaseOrder:
        """A change order: new quantity or price on one line. The quantity
        cannot drop below what we already received."""
        po = self.pos[po_id]
        if po.status in ("closed", "cancelled"):
            raise ValueError(f"{po_id} is {po.status}.")
        line = po.line(line_no)
        if qty is not None:
            qty = Decimal(str(qty))
            if qty < line.qty_received:
                raise ValueError(f"Line {line_no}: {line.qty_received} already received.")
            self.po_log.append({"date": on, "po_id": po_id, "line_no": line_no, "field": "qty",
                                "old": line.qty, "new": qty, "changed_by": changed_by})
            line.qty = qty
        if unit_price is not None:
            unit_price = Decimal(str(unit_price))
            if line.qty_received > 0:
                raise ValueError("Price cannot change after goods are received.")
            self.po_log.append({"date": on, "po_id": po_id, "line_no": line_no,
                                "field": "unit_price", "old": line.unit_price,
                                "new": unit_price, "changed_by": changed_by})
            line.unit_price = unit_price
        po.revision += 1
        self._update_po_status(po)
        return po

    def cancel_po(self, po_id: str, by: str, on: date) -> PurchaseOrder:
        po = self.pos[po_id]
        if any(l.qty_received > 0 for l in po.lines):
            raise ValueError(f"{po_id} has receipts; close it instead of cancelling.")
        self.po_log.append({"date": on, "po_id": po_id, "line_no": None, "field": "status",
                            "old": po.status, "new": "cancelled", "changed_by": by})
        po.status = "cancelled"
        return po

    def close_po(self, po_id: str, by: str, on: date) -> PurchaseOrder:
        """Short-close: we will not wait for the rest. Open quantities drop to zero."""
        po = self.pos[po_id]
        for l in po.lines:
            l.qty = max(l.qty_received, l.qty_invoiced)
        self.po_log.append({"date": on, "po_id": po_id, "line_no": None, "field": "status",
                            "old": po.status, "new": "closed", "changed_by": by})
        po.status = "closed"
        return po

    @staticmethod
    def _update_po_status(po: PurchaseOrder) -> None:
        if po.status in ("closed", "cancelled"):
            return
        if all(l.open_qty == 0 for l in po.lines):
            po.status = "received"
        elif any(l.qty_received > 0 for l in po.lines):
            po.status = "partially_received"
        else:
            po.status = "open"

    # ---------------------------------------------------------- receipt
    def receive(self, receipt: Receipt) -> Receipt:
        if receipt.po.status in ("closed", "cancelled"):
            raise ValueError(f"{receipt.po.po_id} is {receipt.po.status}.")
        for rl in receipt.lines:
            pl = receipt.po.line(rl.po_line)
            if rl.qty > pl.open_qty:
                raise ValueError(f"Line {pl.line_no}: receiving {rl.qty}, only {pl.open_qty} open.")
        entry = self.gl.post(receipt.to_journal(self.rules))
        receipt.entry_id = entry.entry_id
        for rl in receipt.lines:
            pl = receipt.po.line(rl.po_line)
            pl.qty_received += rl.qty
            item = self.items.get(pl.item_id)
            if item is not None and item.stocked and pl.account == self.inventory_account(item):
                self._add_stock(pl.item_id, rl.qty, receipt.value(rl))
        self._update_po_status(receipt.po)
        self.receipts[receipt.receipt_id] = receipt
        # an invoice that was waiting for these goods may match now
        for inv in list(self.invoices.values()):
            if inv.status == "exception" and inv.po is receipt.po:
                self.rematch(inv.voucher_id)
        return receipt

    # ---------------------------------------------------------- invoice
    def find_duplicate(self, inv: SupplierInvoice) -> SupplierInvoice | None:
        """Same supplier and same invoice number (ignoring case and spaces)."""
        key = inv.invoice_no.replace(" ", "").upper()
        for other in self.invoices.values():
            if (other.supplier.supplier_id == inv.supplier.supplier_id
                    and other.invoice_no.replace(" ", "").upper() == key
                    and other.voucher_id != inv.voucher_id):
                return other
        return None

    def enter_invoice(self, inv: SupplierInvoice) -> SupplierInvoice:
        """Check for a duplicate, then match the invoice. Post it only when
        every line matches; otherwise park it as a match exception."""
        dup = self.find_duplicate(inv)
        if dup is not None:
            raise DuplicateInvoiceError(
                f"Invoice {inv.invoice_no} from {inv.supplier.name} is already voucher {dup.voucher_id}.")
        self.invoices[inv.voucher_id] = inv
        if inv.po is not None:
            result = match_invoice(inv, self.tolerance)
            if not result.ok.all():
                inv.status = "exception"
                return inv
            inv.status = "matched"
        return self.post_invoice(inv)

    def rematch(self, voucher_id: str) -> SupplierInvoice:
        """Try the match again, for example after the goods arrived."""
        inv = self.invoices[voucher_id]
        if inv.status != "exception":
            return inv
        if match_invoice(inv, self.tolerance).ok.all():
            inv.status = "matched"
            return self.post_invoice(inv)
        return inv

    def approve_exception(self, voucher_id: str, approved_by: str, reason: str) -> SupplierInvoice:
        """A person looked at the exception and decided to pay it as billed."""
        inv = self.invoices[voucher_id]
        if inv.status != "exception":
            raise ValueError(f"{voucher_id} is {inv.status}, not an exception.")
        inv.approved_by, inv.approval_reason = approved_by, reason
        return self.post_invoice(inv, approved_by)

    def exceptions(self) -> pd.DataFrame:
        """One row per failed check on every invoice waiting in exception."""
        rows = []
        for inv in self.invoices.values():
            if inv.status != "exception":
                continue
            for r in match_invoice(inv, self.tolerance).itertuples():
                if not r.ok:
                    rows.append({"voucher_id": inv.voucher_id, "supplier": inv.supplier.name,
                                 "invoice_no": inv.invoice_no,
                                 "po_id": inv.po.po_id if inv.po else None,
                                 "inv_line": r.inv_line, "check": r.check, "detail": r.detail,
                                 "amount": float(inv.total)})
        return pd.DataFrame(rows, columns=["voucher_id", "supplier", "invoice_no", "po_id",
                                           "inv_line", "check", "detail", "amount"])

    def post_invoice(self, inv: SupplierInvoice, approved_by: str = "") -> SupplierInvoice:
        entry = self.gl.post(inv.to_journal(self.rules))
        inv.entry_id, inv.status = entry.entry_id, "posted"
        for il in inv.lines:
            if il.po_line is not None:
                inv.po.line(il.po_line).qty_invoiced += il.qty
        return inv

    # ---------------------------------------------------------- payment
    def open_amount(self, inv: SupplierInvoice, as_of: date | None = None) -> Decimal:
        paid = sum((p.amount + p.discount for p in self.payments.values()
                    if p.invoice is inv and (as_of is None or p.payment_date <= as_of)), ZERO)
        return inv.total - paid

    def pay(self, payment_id: str, pay_date: date, voucher_id: str, method="ACH",
            amount=None) -> Payment:
        """Pay a posted voucher, in full (default) or in part (amount=...).
        The early payment discount applies only to a full payment in time."""
        inv = self.invoices[voucher_id]
        if inv.status not in ("posted", "partially_paid"):
            raise ValueError(f"Voucher {voucher_id} is {inv.status}; only posted vouchers are paid.")
        supplier = self.suppliers.get(inv.supplier.supplier_id, inv.supplier)
        if supplier.status != "active":
            raise ValueError(f"Supplier {supplier.supplier_id} is {supplier.status}; payment blocked.")
        open_amt = self.open_amount(inv)
        discount = ZERO
        if amount is None:
            if inv.discount_date and pay_date <= inv.discount_date and inv.status == "posted":
                discount = money(open_amt * inv.supplier.discount_pct)
            cash = open_amt - discount
        else:
            cash = money(amount)
            if cash <= 0 or cash > open_amt:
                raise ValueError(f"Payment must be above 0 and at most the open amount {open_amt}.")
        pay = Payment(payment_id, pay_date, inv, cash, discount, method)
        entry = self.gl.post(pay.to_journal(self.rules))
        pay.entry_id = entry.entry_id
        self.payments[payment_id] = pay
        inv.status = "paid" if self.open_amount(inv) == 0 else "partially_paid"
        return pay

    def payment_proposal(self, run_date: date, pay_through: date) -> pd.DataFrame:
        """Which vouchers the next payment run should pay: posted, due by
        pay_through or still inside their discount window. Suppliers on
        hold are listed but flagged, so a person can see what is blocked."""
        rows = []
        for inv in self.invoices.values():
            if inv.status not in ("posted", "partially_paid") or inv.invoice_date > run_date:
                continue
            supplier = self.suppliers.get(inv.supplier.supplier_id, inv.supplier)
            take_discount = (inv.discount_date is not None and run_date <= inv.discount_date
                             and inv.status == "posted")
            if not (inv.due_date <= pay_through or take_discount):
                continue
            open_amt = self.open_amount(inv)
            discount = money(open_amt * inv.supplier.discount_pct) if take_discount else ZERO
            rows.append({"voucher_id": inv.voucher_id, "supplier_id": supplier.supplier_id,
                         "supplier": supplier.name, "due_date": inv.due_date,
                         "open_amount": float(open_amt), "discount": float(discount),
                         "pay_amount": float(open_amt - discount),
                         "hold": supplier.status != "active"})
        return pd.DataFrame(rows, columns=["voucher_id", "supplier_id", "supplier", "due_date",
                                           "open_amount", "discount", "pay_amount", "hold"])

    def payment_run(self, run_id: str, run_date: date, pay_through: date,
                    method="ACH") -> list[Payment]:
        """Pay everything in the proposal that is not on hold. Payment ids
        are the run id plus a counter, like RUN-0412-001."""
        proposal = self.payment_proposal(run_date, pay_through)
        paid = []
        for n, row in enumerate(proposal[~proposal.hold].itertuples(), start=1):
            paid.append(self.pay(f"{run_id}-{n:03d}", run_date, row.voucher_id, method))
        return paid

    # ---------------------------------------------------------- reports
    def ap_open_items(self, as_of: date) -> pd.DataFrame:
        rows = []
        for inv in self.invoices.values():
            if inv.entry_id is None or inv.invoice_date > as_of:
                continue
            open_amt = self.open_amount(inv, as_of)
            if open_amt > 0:
                rows.append({"voucher_id": inv.voucher_id, "supplier": inv.supplier.name,
                             "invoice_no": inv.invoice_no, "invoice_date": inv.invoice_date,
                             "due_date": inv.due_date, "open_amount": float(open_amt),
                             "days_overdue": max(0, (as_of - inv.due_date).days)})
        return pd.DataFrame(rows, columns=["voucher_id", "supplier", "invoice_no", "invoice_date",
                                           "due_date", "open_amount", "days_overdue"])

    def gr_ir_open(self) -> pd.DataFrame:
        """PO lines received but not yet fully invoiced (or invoiced but not received)."""
        rows = []
        for po in self.pos.values():
            for l in po.lines:
                diff = l.qty_received - l.qty_invoiced
                if diff != 0:
                    rows.append({"po_id": po.po_id, "line_no": l.line_no, "item_id": l.item_id,
                                 "supplier": po.supplier.name,
                                 "qty_received": float(l.qty_received),
                                 "qty_invoiced": float(l.qty_invoiced),
                                 "open_value": float(money(diff * l.unit_price))})
        return pd.DataFrame(rows, columns=["po_id", "line_no", "item_id", "supplier",
                                           "qty_received", "qty_invoiced", "open_value"])

    def inventory_frame(self) -> pd.DataFrame:
        """Quantity, value and average cost of every stocked item we hold."""
        rows = [{"item_id": k, "qty": float(v["qty"]), "value": float(money(v["value"])),
                 "avg_cost": float(self.average_cost(k))}
                for k, v in sorted(self.stock.items()) if v["qty"] != 0 or v["value"] != 0]
        return pd.DataFrame(rows, columns=["item_id", "qty", "value", "avg_cost"])

    def reconcile(self, as_of: date) -> pd.DataFrame:
        """Sub-ledger totals must equal the GL control accounts."""
        ap_sub = money(self.ap_open_items(as_of).open_amount.sum())
        grir_sub = money(self.gr_ir_open().open_value.sum())
        rows = [("Accounts payable", self.rules.accounts_payable, ap_sub,
                 self.gl.balance(self.rules.accounts_payable, as_of)),
                ("GR/IR clearing", self.rules.gr_ir, grir_sub,
                 self.gl.balance(self.rules.gr_ir, as_of))]
        df = pd.DataFrame(rows, columns=["control", "account", "subledger", "gl"])
        df["difference"] = df.gl - df.subledger
        return df

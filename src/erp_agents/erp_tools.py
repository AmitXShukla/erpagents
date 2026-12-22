"""Ready-made, read-only tools over Pinecrest's ERP.

Each tool is a small function with a clear name, typed parameters and a
docstring. `erp_toolbox(erp)` puts them in one ToolBox. None of them
changes anything: they only read the ledger (book 1), procure to pay
(book 2) and order to cash (book 3).
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from .company import PinecrestERP
from .tools import Tool, ToolBox, tool


def erp_tools(erp: PinecrestERP) -> list[Tool]:
    """Build the read-only tools for one PinecrestERP."""

    @tool(keywords=("cash", "bank", "money"))
    def cash_balance(as_of: date) -> dict:
        """Cash in the operating bank account (1000) and card money not yet paid out by the card processor (1050) on a date.

        Args:
            as_of: The date, like 2026-01-31.
        """
        bank = erp.gl.balance("1000", as_of)
        cards = erp.gl.balance("1050", as_of)
        return {"as_of": as_of, "bank_account_1000": bank, "card_clearing_1050": cards,
                "total_cash": bank + cards}

    @tool(keywords=("account", "balance", "gl", "ledger"))
    def account_balance(account: str, as_of: date) -> dict:
        """The balance of one general ledger account on a date, in the account's normal direction.

        Args:
            account: The four-digit account number, like 2000 for accounts payable.
            as_of: The date, like 2026-01-31.
        """
        if account not in erp.gl.chart:
            raise ValueError(f"Account {account} is not in the chart of accounts.")
        acct = erp.gl.chart[account]
        return {"account": account, "name": acct.name, "type": acct.type.value, "as_of": as_of,
                "balance": erp.gl.balance(account, as_of)}

    @tool(keywords=("trial", "balance", "accounts", "ledger"))
    def trial_balance(as_of: date) -> pd.DataFrame:
        """The trial balance: every account with its total debits and credits on a date.

        Args:
            as_of: The date, like 2026-01-31.
        """
        return erp.gl.trial_balance(as_of)

    @tool(keywords=("sales", "revenue", "orders", "sold"))
    def sales_summary(start: date, end: date) -> pd.DataFrame:
        """Customer invoices between two dates, by sales channel (web and wholesale): count, merchandise, shipping, tax and total.

        Args:
            start: First invoice date, like 2026-01-01.
            end: Last invoice date, like 2026-01-31.
        """
        rows = [{"channel": inv.order.channel, "merchandise": float(inv.merchandise),
                 "shipping": float(inv.shipping), "tax": float(inv.tax), "total": float(inv.total)}
                for inv in erp.o2c.invoices.values() if start <= inv.invoice_date <= end]
        df = pd.DataFrame(rows, columns=["channel", "merchandise", "shipping", "tax", "total"])
        out = df.groupby("channel").agg(invoices=("total", "size"), merchandise=("merchandise", "sum"),
                                        shipping=("shipping", "sum"), tax=("tax", "sum"),
                                        total=("total", "sum")).reset_index()
        return out.round(2)

    @tool(keywords=("customer", "shop", "wholesale", "who"))
    def find_customer(name: str) -> list[dict]:
        """Find wholesale customers whose name contains the given text (not case sensitive).

        Args:
            name: Part of the customer's name, like "Champlain".
        """
        text = name.lower()
        return [{"customer_id": c.customer_id, "name": c.name, "channel": c.channel, "state": c.state,
                 "terms_days": c.terms_days, "credit_limit": c.credit_limit, "status": c.status}
                for c in erp.o2c.customers.values()
                if c.channel == "wholesale" and text in c.name.lower()]

    @tool(keywords=("customer", "owe", "owes", "receivable", "balance"))
    def customer_balance(customer_id: str, as_of: date) -> dict:
        """What one customer owes us on a date: open invoices and how late they are.

        Args:
            customer_id: The customer id, like CUS-W006.
            as_of: The date, like 2026-01-31.
        """
        if customer_id not in erp.o2c.customers:
            raise ValueError(f"No customer {customer_id}.")
        items = erp.o2c.ar_open_items(as_of)
        items = items[items.customer_id == customer_id]
        c = erp.o2c.customers[customer_id]
        return {"customer_id": customer_id, "name": c.name, "as_of": as_of,
                "open_amount": round(float(items.open_amount.sum()), 2),
                "credit_limit": c.credit_limit, "status": c.status,
                "open_invoices": items[["invoice_id", "invoice_date", "due_date", "open_amount",
                                        "days_overdue"]].to_dict(orient="records")}

    @tool(keywords=("aging", "receivable", "late", "overdue", "customers", "owe"))
    def receivables_aging(as_of: date) -> pd.DataFrame:
        """Accounts receivable aging: what each customer owes, split by how many days past due.

        Args:
            as_of: The date, like 2026-01-31.
        """
        return erp.o2c.aging_report(as_of)

    @tool(keywords=("supplier", "vendor", "who"))
    def find_supplier(name: str) -> list[dict]:
        """Find suppliers whose name contains the given text (not case sensitive).

        Args:
            name: Part of the supplier's name, like "Northfork".
        """
        text = name.lower()
        return [{"supplier_id": s.supplier_id, "name": s.name, "category": s.category,
                 "terms_days": s.payment_terms_days, "status": s.status}
                for s in erp.p2p.suppliers.values() if text in s.name.lower()]

    @tool(keywords=("payable", "owe", "bills", "suppliers", "unpaid", "vendor"))
    def payables_open(as_of: date) -> pd.DataFrame:
        """Supplier invoices that are posted and not yet paid on a date, with due dates.

        Args:
            as_of: The date, like 2026-01-31.
        """
        return erp.p2p.ap_open_items(as_of)

    @tool(keywords=("supplier", "invoices", "vouchers", "bills", "vendor"))
    def supplier_invoices(supplier_id: str | None = None) -> pd.DataFrame:
        """Supplier invoices (vouchers) with their status: posted, exception, partially_paid or paid.

        Args:
            supplier_id: Only this supplier, like SUP-0007. Leave out for all suppliers.
        """
        rows = [{"voucher_id": v.voucher_id, "supplier_id": v.supplier.supplier_id, "supplier": v.supplier.name,
                 "invoice_no": v.invoice_no, "invoice_date": v.invoice_date, "po_id": v.po.po_id if v.po else "",
                 "total": float(v.total), "status": v.status}
                for v in erp.p2p.invoices.values()
                if supplier_id is None or v.supplier.supplier_id == supplier_id]
        return pd.DataFrame(rows)

    @tool(keywords=("exception", "match", "failed", "mismatch", "stuck", "price"))
    def match_exceptions() -> pd.DataFrame:
        """Supplier invoices that failed the three-way match (price or quantity), one row per problem line."""
        ex = erp.p2p.exceptions()
        return ex.rename(columns={"amount": "voucher_total"})

    @tool(keywords=("stock", "inventory", "units", "shelf", "available"))
    def stock_on_hand(sku: str) -> pd.DataFrame:
        """Units of one product on the shelf, reserved for orders and available, in each fulfillment center.

        Args:
            sku: The product code, like TNT-1001.
        """
        if sku not in erp.o2c.products:
            raise ValueError(f"No product {sku}.")
        inv = erp.o2c.inventory_frame()
        return inv[inv.sku == sku]

    @tool(keywords=("purchase", "order", "po", "open", "ordered"))
    def open_purchase_orders(supplier_id: str | None = None) -> pd.DataFrame:
        """Purchase orders that are not fully received, with ordered and received quantities.

        Args:
            supplier_id: Only this supplier, like SUP-0003. Leave out for all suppliers.
        """
        rows = []
        for po in erp.p2p.pos.values():
            if po.status in ("closed", "cancelled", "received"):
                continue
            if supplier_id and po.supplier.supplier_id != supplier_id:
                continue
            rows.append({"po_id": po.po_id, "po_date": po.po_date, "supplier": po.supplier.name,
                         "status": po.status, "qty_ordered": float(sum(l.qty for l in po.lines)),
                         "qty_received": float(sum(l.qty_received for l in po.lines)),
                         "amount": float(po.total)})
        return pd.DataFrame(rows)

    return [cash_balance, account_balance, trial_balance, sales_summary, find_customer, customer_balance,
            receivables_aging, find_supplier, payables_open, supplier_invoices, match_exceptions,
            stock_on_hand, open_purchase_orders]


def erp_toolbox(erp: PinecrestERP) -> ToolBox:
    return ToolBox(erp_tools(erp))

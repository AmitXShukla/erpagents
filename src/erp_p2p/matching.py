"""Three-way match: purchase order, receipt and invoice must agree.

Before we pay a bill we check three things, line by line:

1. Did we order it?          (the invoice line points to a PO line)
2. Did we receive it?        (invoiced qty <= received qty)
3. Is the price right?       (invoice price close to the PO price)

Small differences are allowed by a **tolerance**. Anything outside the
tolerance becomes a **match exception** (MXP in many ERPs) and waits
for a person to look at it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from .documents import SupplierInvoice


@dataclass(frozen=True)
class Tolerance:
    qty_pct: Decimal = Decimal("0.00")      # extra quantity allowed, as a share of received
    price_pct: Decimal = Decimal("0.02")    # 2% price difference allowed
    price_amount: Decimal = Decimal("5.00") # but never more than $5 per line


def match_invoice(inv: SupplierInvoice, tol: Tolerance = Tolerance()) -> pd.DataFrame:
    """Return one row per invoice line with the result of each check."""
    rows = []
    for i, il in enumerate(inv.lines, start=1):
        if il.po_line is None or inv.po is None:
            rows.append({"inv_line": i, "po_line": None, "check": "no_po",
                         "ok": False, "detail": "Invoice line has no purchase order"})
            continue
        pl = inv.po.line(il.po_line)
        allowed_qty = pl.qty_received * (1 + tol.qty_pct) - (pl.qty_invoiced)
        qty_ok = il.qty <= allowed_qty
        price_diff = abs(il.unit_price - pl.unit_price)
        line_diff = price_diff * il.qty
        price_ok = (price_diff <= pl.unit_price * tol.price_pct
                    and line_diff <= tol.price_amount)
        problems = []
        if not qty_ok:
            problems.append(f"billed {float(il.qty):g} but only {float(allowed_qty):g} "
                            "received and not yet billed")
        if not price_ok:
            problems.append(f"price {il.unit_price:.2f} vs PO {pl.unit_price:.2f}")
        rows.append({"inv_line": i, "po_line": pl.line_no,
                     "check": "ok" if not problems else ("qty" if not qty_ok else "price"),
                     "ok": not problems, "detail": "; ".join(problems) or "matched"})
    return pd.DataFrame(rows, columns=["inv_line", "po_line", "check", "ok", "detail"])


def is_matched(inv: SupplierInvoice, tol: Tolerance = Tolerance()) -> bool:
    result = match_invoice(inv, tol)
    return bool(len(result)) and bool(result.ok.all())

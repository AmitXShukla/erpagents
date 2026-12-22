"""Stock levels, demand and reorder points for the replenishment agent.

The reorder point is the stock we need to cover demand while we wait for
a new delivery, plus a little extra (safety stock):

    reorder point = daily demand x (lead days + review days) + safety stock

We use January's shipments as the demand. Book 2 (procure to pay) and
book 3 (inventory for online selling) explain these ideas in detail.
"""

from __future__ import annotations

import math
from datetime import date

import pandas as pd

from .company import CATEGORY_SUPPLIER, PinecrestERP


def demand_by_sku(erp: PinecrestERP, start: date, end: date) -> pd.DataFrame:
    """Units ordered per sku and location between two dates (shipped or still waiting)."""
    rows = []
    for o in erp.o2c.orders.values():
        if start <= o.order_date <= end and o.channel == "web":
            for l in o.lines:
                rows.append({"sku": l.sku, "location": o.location, "qty": l.qty})
    df = pd.DataFrame(rows, columns=["sku", "location", "qty"])
    return df.groupby(["sku", "location"], as_index=False).qty.sum()


def on_order(erp: PinecrestERP) -> pd.DataFrame:
    """Units on open purchase orders, not yet received."""
    rows = [{"sku": l.item_id, "location": l.location, "on_order": float(l.qty - l.qty_received)}
            for po in erp.p2p.pos.values() if po.status not in ("closed", "cancelled")
            for l in po.lines if l.qty > l.qty_received]
    df = pd.DataFrame(rows, columns=["sku", "location", "on_order"])
    return df.groupby(["sku", "location"], as_index=False).on_order.sum()


def reorder_report(erp: PinecrestERP, review_days: int = 7, safety_days: int = 7,
                   start: date = date(2026, 1, 1), end: date = date(2026, 1, 31)) -> pd.DataFrame:
    """One row per sku and location: available, on order, daily demand, reorder point and a suggested quantity."""
    days = (end - start).days + 1
    inv = erp.o2c.inventory_frame()[["sku", "location", "on_hand", "reserved", "available"]]
    dem = demand_by_sku(erp, start, end)
    df = inv.merge(dem, on=["sku", "location"], how="left").merge(on_order(erp), on=["sku", "location"], how="left")
    df = df.fillna({"qty": 0, "on_order": 0})
    waiting = erp.o2c.backorders().groupby(["sku", "location"]).qty_backordered.sum().rename("backordered")
    df = df.merge(waiting, on=["sku", "location"], how="left").fillna({"backordered": 0})
    df["daily_demand"] = (df.qty / days).round(2)
    df["supplier_id"] = df.sku.map(lambda s: CATEGORY_SUPPLIER[erp.o2c.products[s].category])
    df["lead_days"] = df.supplier_id.map(erp.notes["lead_days"])
    df["reorder_point"] = (df.daily_demand * (df.lead_days + review_days + safety_days)).apply(math.ceil)
    df["position"] = df.available + df.on_order - df.backordered
    target = df.daily_demand * (df.lead_days + review_days + safety_days + 30)   # about a month after arrival
    df["suggested_qty"] = (target - df.position).clip(lower=0).apply(lambda q: int(math.ceil(q / 5) * 5))
    df.loc[df.position > df.reorder_point, "suggested_qty"] = 0
    df["unit_cost"] = df.sku.map(lambda s: float(erp.o2c.products[s].unit_cost))
    cols = ["sku", "location", "supplier_id", "available", "on_order", "backordered", "daily_demand",
            "lead_days", "reorder_point", "position", "suggested_qty", "unit_cost"]
    return df[cols].sort_values(["supplier_id", "sku", "location"]).reset_index(drop=True)

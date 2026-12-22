"""Turn the documents inside an OrderToCash object into flat tables.

ERP databases store each document as a header table (one row per
document) and a line table (one row per line). These helpers build the
same tables as pandas DataFrames, so we can join, filter and chart them.
"""

from __future__ import annotations

import pandas as pd

from .o2c import ClearingOnly, OrderToCash


def to_frames(o2c: OrderToCash) -> dict[str, pd.DataFrame]:
    cust, prod, oh, ol, sh, sl, ih, il, pay, pyo = ([] for _ in range(10))
    for c in o2c.customers.values():
        cust.append({"customer_id": c.customer_id, "name": c.name, "channel": c.channel,
                     "state": c.state, "city": c.city, "terms_days": c.terms_days,
                     "credit_limit": float(c.credit_limit), "tax_exempt": c.tax_exempt,
                     "status": c.status})
    for p in o2c.products.values():
        prod.append({"sku": p.sku, "style_id": p.style_id, "name": p.name, "category": p.category,
                     "size": p.size, "unit_cost": float(p.unit_cost), "list_price": float(p.list_price),
                     "weight_lb": float(p.weight_lb), "gtin": p.gtin, "tax_code": p.tax_code,
                     "season": p.season, "status": p.status})
    for o in o2c.orders.values():
        oh.append({"order_id": o.order_id, "order_date": o.order_date, "customer_id": o.customer.customer_id,
                   "channel": o.channel, "ship_to_state": o.ship_to_state, "promo_code": o.promo_code,
                   "payment_method": o.payment_method, "location": o.location,
                   "merchandise": float(o.merchandise),
                   "discount": float(o.discount), "status": o.status})
        for l in o.lines:
            ol.append({"order_id": o.order_id, "line_no": l.line_no, "sku": l.sku, "qty": l.qty,
                       "list_price": float(l.list_price), "discount_pct": float(l.discount_pct),
                       "unit_price": float(l.unit_price), "amount": float(l.amount),
                       "qty_reserved": l.qty_reserved, "qty_shipped": l.qty_shipped,
                       "qty_cancelled": l.qty_cancelled, "qty_backordered": l.qty_backordered})
    for s in o2c.shipments.values():
        sh.append({"shipment_id": s.shipment_id, "ship_date": s.ship_date, "order_id": s.order.order_id,
                   "location": s.location, "carrier": s.carrier, "tracking_no": s.tracking_no,
                   "weight_lb": float(s.weight_lb), "carrier_cost": float(s.carrier_cost),
                   "cost": float(s.cost), "entry_id": s.entry_id})
        for n, l in enumerate(s.lines, 1):
            sl.append({"shipment_id": s.shipment_id, "line_no": n, "order_line": l.order_line,
                       "sku": l.sku, "qty": l.qty, "unit_cost": float(l.unit_cost), "cost": float(l.cost)})
    for i in o2c.invoices.values():
        ih.append({"invoice_id": i.invoice_id, "invoice_date": i.invoice_date,
                   "order_id": i.order.order_id, "customer_id": i.customer.customer_id,
                   "shipment_id": i.shipment.shipment_id if i.shipment else None,
                   "merchandise": float(i.merchandise), "shipping": float(i.shipping),
                   "tax": float(i.tax), "total": float(i.total), "due_date": i.due_date,
                   "amount_paid": float(i.amount_paid), "amount_credited": float(i.amount_credited),
                   "amount_refunded": float(i.amount_refunded), "balance_due": float(i.balance_due),
                   "status": i.status, "entry_id": i.entry_id})
        for n, l in enumerate(i.lines, 1):
            il.append({"invoice_id": i.invoice_id, "line_no": n, "order_line": l.order_line, "sku": l.sku,
                       "qty": l.qty, "unit_price": float(l.unit_price), "amount": float(l.amount),
                       "tax": float(l.tax)})
    for p in o2c.payments.values():
        clearing = isinstance(p.invoice, ClearingOnly)
        pay.append({"payment_id": p.payment_id, "payment_date": p.payment_date,
                    "invoice_id": None if clearing else p.invoice.invoice_id,
                    "customer_id": None if clearing else p.invoice.customer.customer_id,
                    "amount": float(p.amount), "discount": float(p.discount), "method": p.method,
                    "payout_id": p.payout_id or None, "entry_id": p.entry_id})
    for p in o2c.payouts.values():
        pyo.append({"payout_id": p.payout_id, "payout_date": p.payout_date, "payments": len(p.payments),
                    "gross": float(p.gross), "fees": float(p.fees), "deductions": float(p.deductions),
                    "net": float(p.net),
                    "entry_id": p.entry_id})
    extra = {
        "authorization": pd.DataFrame([vars(a) | {"amount": float(a.amount), "captured": float(a.captured)}
                                       for a in o2c.authorizations.values()]),
        "gift_card": pd.DataFrame([{"card_id": g.card_id, "sold_date": g.sold_date, "amount": float(g.amount),
                                    "redeemed": float(g.redeemed), "balance": float(g.balance),
                                    "status": g.status} for g in o2c.gift_cards.values()]),
        "deposit": pd.DataFrame([{"deposit_id": d.deposit_id, "deposit_date": d.deposit_date,
                                  "customer_id": d.customer.customer_id, "amount": float(d.amount),
                                  "applied": float(d.applied), "balance": float(d.balance), "method": d.method,
                                  "order_id": d.order_id} for d in o2c.deposits.values()]),
        "return_header": pd.DataFrame([{"rma_id": r.rma_id, "rma_date": r.rma_date,
                                        "order_id": r.order.order_id, "invoice_id": r.invoice.invoice_id,
                                        "reason": r.reason, "status": r.status,
                                        "received_date": r.received_date, "location": r.location,
                                        "merchandise": float(r.merchandise)} for r in o2c.returns.values()]),
        "return_line": pd.DataFrame([{"rma_id": r.rma_id, "line_no": n, "order_line": l.order_line,
                                      "sku": l.sku, "qty": l.qty, "unit_price": float(l.unit_price),
                                      "unit_cost": float(l.unit_cost), "tax": float(l.tax),
                                      "condition": l.condition}
                                     for r in o2c.returns.values() for n, l in enumerate(r.lines, 1)]),
        "credit_memo": pd.DataFrame([{"credit_id": c.credit_id, "credit_date": c.credit_date,
                                      "invoice_id": c.invoice.invoice_id, "rma_id": c.rma_id,
                                      "merchandise": float(c.merchandise), "tax": float(c.tax),
                                      "restocking_fee": float(c.restocking_fee), "total": float(c.total),
                                      "reason": c.reason, "entry_id": c.entry_id}
                                     for c in o2c.credit_memos.values()]),
        "refund": pd.DataFrame([{"refund_id": r.refund_id, "refund_date": r.refund_date,
                                 "invoice_id": r.invoice.invoice_id, "amount": float(r.amount), "method": r.method,
                                 "payout_id": r.payout_id or None, "entry_id": r.entry_id}
                                for r in o2c.refunds.values()]),
        "chargeback": pd.DataFrame([{"chargeback_id": c.chargeback_id, "chargeback_date": c.chargeback_date,
                                     "payment_id": c.payment.payment_id, "amount": float(c.amount),
                                     "fee": float(c.fee), "reason": c.reason, "status": c.status,
                                     "payout_id": c.payout_id or None} for c in o2c.chargebacks.values()]),
        "write_off": pd.DataFrame([{"writeoff_id": w.writeoff_id, "writeoff_date": w.writeoff_date,
                                    "invoice_id": w.invoice.invoice_id, "amount": float(w.amount),
                                    "reason": w.reason} for w in o2c.writeoffs.values()]),
        "customer_log": pd.DataFrame(o2c.customer_log),
        "order_log": pd.DataFrame(o2c.order_log),
    }
    return extra | {
        "customer": pd.DataFrame(cust), "product": pd.DataFrame(prod),
        "order_header": pd.DataFrame(oh), "order_line": pd.DataFrame(ol),
        "shipment_header": pd.DataFrame(sh), "shipment_line": pd.DataFrame(sl),
        "invoice_header": pd.DataFrame(ih), "invoice_line": pd.DataFrame(il),
        "payment": pd.DataFrame(pay), "payout": pd.DataFrame(pyo),
    }

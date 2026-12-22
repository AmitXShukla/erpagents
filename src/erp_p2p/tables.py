"""Turn the documents inside a ProcureToPay object into flat tables.

ERP databases store each document as a header table (one row per
document) and a line table (one row per line). These helpers build the
same tables as pandas DataFrames, so we can join, filter and chart them.
"""

from __future__ import annotations

import pandas as pd

from .procurement import ProcureToPay


def to_frames(p2p: ProcureToPay) -> dict[str, pd.DataFrame]:
    req_h, req_l, po_h, po_l, rc_h, rc_l, vc_h, vc_l, pay, msr_h, msr_l = ([] for _ in range(11))
    for m in p2p.msrs.values():
        msr_h.append({"msr_id": m.msr_id, "msr_date": m.msr_date, "department": m.department,
                      "from_location": m.from_location, "to_location": m.to_location,
                      "requester": m.requester, "status": m.status, "entry_id": m.entry_id})
        for n, l in enumerate(m.lines, 1):
            msr_l.append({"msr_id": m.msr_id, "line_no": n, "item_id": l.item_id, "qty": float(l.qty)})
    for r in p2p.requisitions.values():
        req_h.append({"req_id": r.req_id, "req_date": r.req_date, "requester": r.requester,
                      "department": r.department, "location": r.location,
                      "status": r.status, "approved_by": r.approved_by})
        for n, l in enumerate(r.lines, 1):
            req_l.append({"req_id": r.req_id, "line_no": n, "item_id": l.item_id,
                          "qty": float(l.qty), "need_by": l.need_by})
    for po in p2p.pos.values():
        po_h.append({"po_id": po.po_id, "po_date": po.po_date, "supplier_id": po.supplier.supplier_id,
                     "req_id": po.req_id, "buyer": po.buyer, "status": po.status,
                     "revision": po.revision,
                     "total": float(po.total)})
        for l in po.lines:
            po_l.append({"po_id": po.po_id, "line_no": l.line_no, "item_id": l.item_id,
                         "qty": float(l.qty), "unit_price": float(l.unit_price),
                         "amount": float(l.amount), "account": l.account,
                         "department": l.department, "location": l.location,
                         "qty_received": float(l.qty_received), "qty_invoiced": float(l.qty_invoiced)})
    for rc in p2p.receipts.values():
        rc_h.append({"receipt_id": rc.receipt_id, "receipt_date": rc.receipt_date,
                     "po_id": rc.po.po_id, "entry_id": rc.entry_id})
        for n, l in enumerate(rc.lines, 1):
            rc_l.append({"receipt_id": rc.receipt_id, "line_no": n, "po_id": rc.po.po_id,
                         "po_line": l.po_line, "qty": float(l.qty),
                         "qty_rejected": float(l.qty_rejected), "value": float(rc.value(l))})
    for v in p2p.invoices.values():
        vc_h.append({"voucher_id": v.voucher_id, "invoice_no": v.invoice_no,
                     "invoice_date": v.invoice_date, "supplier_id": v.supplier.supplier_id,
                     "po_id": v.po.po_id if v.po else None, "merchandise": float(v.merchandise),
                     "freight": float(v.freight), "tax": float(v.tax), "total": float(v.total),
                     "due_date": v.due_date, "status": v.status, "entry_id": v.entry_id})
        for n, l in enumerate(v.lines, 1):
            vc_l.append({"voucher_id": v.voucher_id, "line_no": n, "po_line": l.po_line,
                         "qty": float(l.qty), "unit_price": float(l.unit_price),
                         "amount": float(l.amount)})
    for p in p2p.payments.values():
        pay.append({"payment_id": p.payment_id, "payment_date": p.payment_date,
                    "voucher_id": p.invoice.voucher_id, "supplier_id": p.invoice.supplier.supplier_id,
                    "amount": float(p.amount), "discount": float(p.discount),
                    "method": p.method, "entry_id": p.entry_id})
    return {
        "requisition_header": pd.DataFrame(req_h), "requisition_line": pd.DataFrame(req_l),
        "po_header": pd.DataFrame(po_h), "po_line": pd.DataFrame(po_l),
        "receipt_header": pd.DataFrame(rc_h), "receipt_line": pd.DataFrame(rc_l),
        "voucher_header": pd.DataFrame(vc_h), "voucher_line": pd.DataFrame(vc_l),
        "payment": pd.DataFrame(pay),
        "msr_header": pd.DataFrame(msr_h), "msr_line": pd.DataFrame(msr_l),
    }

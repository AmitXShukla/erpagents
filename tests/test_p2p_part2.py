from datetime import date
from decimal import Decimal

import pytest

from erp_p2p import (DuplicateInvoiceError, MaterialServiceRequest, Receipt, Requisition,
                     SupplierInvoice)
from erp_p2p.sample_data import new_cedar_valley
from erp_p2p.statements import balance_sheet, income_statement


def bought_gloves(p2p, qty=100):
    po = p2p.create_po("PO-1", date(2020, 3, 2), "SUP-0105")
    po.add("ITM-20001", qty, "8.90", "1220", "D410", "DC1")
    p2p.receive(Receipt("RCV-1", date(2020, 3, 5), po).add(1, qty))
    return po


def test_approval_limits():
    gl, p2p = new_cedar_valley()
    req = Requisition("REQ-1", date(2020, 3, 1), "ana", "D130", "FRE").add("ITM-50001", 1)
    p2p.submit(req)
    with pytest.raises(PermissionError):
        p2p.approve("REQ-1", "ben", role="manager")
    p2p.approve("REQ-1", "cara", role="director")
    assert req.status == "approved"


def test_issue_moves_value_to_expense_at_average_cost():
    gl, p2p = new_cedar_valley()
    po = bought_gloves(p2p, 100)
    po2 = p2p.create_po("PO-2", date(2020, 3, 6), "SUP-0105")
    po2.add("ITM-20001", 100, "10.90", "1220", "D410", "DC1")
    p2p.receive(Receipt("RCV-2", date(2020, 3, 9), po2).add(1, 100))
    assert p2p.average_cost("ITM-20001") == Decimal("9.90")
    msr = MaterialServiceRequest("MSR-1", date(2020, 3, 10), "D110", "FRE").add("ITM-20001", 50)
    p2p.issue(msr)
    assert gl.balance("6750") == Decimal("495.00")
    assert p2p.on_hand("ITM-20001") == 150
    assert float(p2p.inventory_frame().value.sum()) == float(gl.balance("1220"))


def test_po_change_close_and_cancel():
    gl, p2p = new_cedar_valley()
    po = p2p.create_po("PO-9", date(2020, 3, 2), "SUP-0101")
    po.add("ITM-10001", 40, "58.00", "1220")
    p2p.change_po("PO-9", 1, "buyer1", date(2020, 3, 3), qty=60)
    assert po.revision == 1 and po.line(1).qty == 60
    p2p.receive(Receipt("RCV-9", date(2020, 3, 6), po).add(1, 45))
    with pytest.raises(ValueError):
        p2p.cancel_po("PO-9", "buyer1", date(2020, 3, 7))
    p2p.close_po("PO-9", "buyer1", date(2020, 3, 7))
    assert po.status == "closed" and po.line(1).open_qty == 0


def test_duplicate_exception_and_rematch():
    gl, p2p = new_cedar_valley()
    po = p2p.create_po("PO-5", date(2020, 3, 2), "SUP-0105")
    po.add("ITM-20005", 10, "24.00", "1220")
    inv = SupplierInvoice("VCH-1", "BW-1", date(2020, 3, 3), po.supplier, po).add(1, 10, "24.00")
    p2p.enter_invoice(inv)
    assert inv.status == "exception"          # billed before the goods arrived
    with pytest.raises(DuplicateInvoiceError):
        p2p.enter_invoice(SupplierInvoice("VCH-2", "bw-1 ", date(2020, 3, 3), po.supplier, po)
                          .add(1, 10, "24.00"))
    p2p.receive(Receipt("RCV-5", date(2020, 3, 6), po).add(1, 10))
    assert inv.status == "posted"             # matched again automatically


def test_supplier_hold_and_payment_run():
    gl, p2p = new_cedar_valley()
    bought_gloves(p2p, 100)
    po = p2p.pos["PO-1"]
    inv = SupplierInvoice("VCH-7", "BW-77", date(2020, 3, 6), po.supplier, po).add(1, 100, "8.90")
    p2p.enter_invoice(inv)
    p2p.update_supplier("SUP-0105", "clerk1", date(2020, 3, 20), remit_to="ACH ****9999")
    assert p2p.payment_run("RUN-1", date(2020, 4, 10), date(2020, 4, 17)) == []
    with pytest.raises(PermissionError):
        p2p.release_supplier("SUP-0105", "clerk1", date(2020, 3, 21))
    p2p.release_supplier("SUP-0105", "manager2", date(2020, 3, 21))
    paid = p2p.payment_run("RUN-2", date(2020, 4, 10), date(2020, 4, 17))
    assert [p.payment_id for p in paid] == ["RUN-2-001"]
    assert inv.status == "paid"
    assert (p2p.reconcile(date(2020, 4, 30)).difference == 0).all()


def test_partial_payment_and_statements():
    gl, p2p = new_cedar_valley()
    bought_gloves(p2p, 100)
    po = p2p.pos["PO-1"]
    p2p.enter_invoice(SupplierInvoice("VCH-8", "BW-88", date(2020, 3, 6), po.supplier, po)
                      .add(1, 100, "8.90"))
    p2p.pay("PAY-1", date(2020, 3, 20), "VCH-8", amount=400)
    assert p2p.invoices["VCH-8"].status == "partially_paid"
    bs = balance_sheet(gl, date(2020, 3, 31)).set_index("line").amount
    assert bs["Total assets"] == bs["Liabilities + equity"]
    inc = income_statement(gl, date(2020, 1, 1), date(2020, 3, 31))
    assert "Net income" in set(inc.line)

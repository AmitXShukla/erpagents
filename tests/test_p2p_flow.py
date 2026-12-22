from datetime import date
from decimal import Decimal

import pytest

from erp_gl import Ledger
from erp_p2p import (Item, ProcureToPay, Receipt, Requisition, Supplier, SupplierInvoice,
                     is_valid_gtin, unspsc_levels)


def make_p2p():
    p2p = ProcureToPay(Ledger())
    p2p.add_item(Item("ITM-1", "Toilet paper, 2-ply, case of 96", "14111704",
                      uom="CS", standard_cost="58.00", essential=True))
    p2p.add_supplier(Supplier("SUP-1", "Northwind Paper", 30, Decimal("0.02"), 10))
    return p2p


def test_unspsc_and_gtin():
    assert unspsc_levels("14111704")["family"] == "14110000"
    assert is_valid_gtin("00012345600012")
    assert not is_valid_gtin("00012345600013")


def test_full_cycle_posts_and_reconciles():
    p2p = make_p2p()
    req = Requisition("REQ-1", date(2025, 3, 2), "nina", "D200", "SEA").add("ITM-1", 10)
    p2p.submit(req)
    with pytest.raises(PermissionError):
        p2p.approve("REQ-1", "nina")
    p2p.approve("REQ-1", "omar")
    po = p2p.create_po("PO-1", date(2025, 3, 3), "SUP-1", req=req)
    assert po.total == Decimal("580.00")
    p2p.receive(Receipt("RCV-1", date(2025, 3, 8), po).add(1, 10))
    assert p2p.gl.balance("2010") == Decimal("580.00")
    inv = SupplierInvoice("VCH-1", "NW-881", date(2025, 3, 9), po.supplier, po).add(1, 10, "58.50")
    p2p.enter_invoice(inv)
    assert inv.status == "posted"
    assert p2p.gl.balance("2010") == Decimal("0.00")
    assert p2p.gl.balance("6710") == Decimal("5.00")
    pay = p2p.pay("PAY-1", date(2025, 3, 15), "VCH-1")
    assert pay.discount == Decimal("11.70")
    assert p2p.gl.balance("2000") == Decimal("0.00")
    rec = p2p.reconcile(date(2025, 3, 31))
    assert (rec.difference == 0).all()


def test_price_exception_is_parked():
    p2p = make_p2p()
    po = p2p.create_po("PO-2", date(2025, 3, 3), "SUP-1")
    po.add("ITM-1", 5, "58.00", "1220")
    p2p.receive(Receipt("RCV-2", date(2025, 3, 4), po).add(1, 5))
    inv = SupplierInvoice("VCH-2", "NW-900", date(2025, 3, 5), po.supplier, po).add(1, 5, "70.00")
    p2p.enter_invoice(inv)
    assert inv.status == "exception"
    assert inv.entry_id is None

from datetime import date, datetime
from decimal import Decimal

import pytest

from erp_o2c import CreditHoldError, Customer, to_frames
from erp_o2c.customers import duplicate_customers, mask_email
from erp_o2c.sample_data import new_pinecrest, web_customers, customers_frame

D = date(2024, 11, 29)


def shop():
    gl, o2c = new_pinecrest()
    for c in web_customers(5):
        o2c.add_customer(c)
    return gl, o2c


def test_checkout_is_idempotent_and_authorizes():
    gl, o2c = shop()
    cart = o2c.new_cart("CART-1", datetime(2024, 11, 29, 9), "CUS-100001")
    cart.add("DJK-5001-M").add("SOK-6002", 2)
    cart.promo_code = "BLACKFRIDAY25"
    o1 = o2c.checkout("CART-1", "SO-1", D)
    o2 = o2c.checkout("CART-1", "SO-2", D)
    assert o1 is o2 and "SO-2" not in o2c.orders
    auth = o2c.authorizations["SO-1"]
    assert auth.status == "authorized" and auth.amount == o2c.cart_totals(cart, D)["total"]
    assert len(gl.entries) == 1                       # only the opening entry: nothing posted yet
    o2c.fulfill("SO-1", D, n=1)
    assert auth.status == "captured"


def test_cancel_releases_reservation_and_voids_auth():
    gl, o2c = shop()
    cart = o2c.new_cart("CART-1", datetime(2024, 11, 29, 9), "CUS-100002")
    cart.add("TNT-1001")
    o = o2c.checkout("CART-1", "SO-1", D)
    before = o2c.available("TNT-1001", o.location)
    o2c.cancel_order("SO-1", D, "changed mind")
    assert o2c.available("TNT-1001", o.location) == before + 1
    assert o.status == "cancelled" and o2c.authorizations["SO-1"].status == "voided"


def test_backorder_then_reserve_after_stock_arrives():
    gl, o2c = shop()
    avail = o2c.available("SNW-7001", "DEN")
    o = o2c.place_order(o2c.new_order("SO-1", D, "CUS-W003", {"SNW-7001": avail + 6}), "DEN")
    assert o.lines[0].qty_backordered == 6
    o2c.receive_stock("SNW-7001", "DEN", 12, on=D)
    assert o2c.reserve("SO-1", D) == 6 and o.lines[0].qty_backordered == 0


def test_credit_hold_and_release():
    gl, o2c = shop()
    big = o2c.new_order("SO-W1", D, "CUS-W006", {"TNT-1002": 90})   # 90 x 191.95 > 15,000
    o2c.place_order(big, "DEN")
    assert big.status == "credit_hold"
    with pytest.raises(CreditHoldError):
        o2c.ship("SHP-1", "SO-W1", D)
    o2c.release_credit_hold("SO-W1", "credit.manager", D)
    assert big.lines[0].qty_reserved > 0


def test_carrier_cost_and_gift_card_and_payout():
    gl, o2c = shop()
    o = o2c.place_order(o2c.new_order("SO-1", D, "CUS-100003", {"TNT-1002": 1}), "DEN")
    shp = o2c.ship("SHP-1", "SO-1", D, post_carrier_cost=True)
    assert shp.carrier_cost > 0 and gl.balance("6620") == shp.carrier_cost
    o2c.sell_gift_card("GC-1", D, 100)
    inv = o2c.invoice("INV-1", "SHP-1")
    o2c.receive_payment("PMT-1", D, "INV-1", 100, method="gift_card", gift_card_id="GC-1")
    o2c.receive_payment("PMT-2", D, "INV-1")              # the rest by card
    assert inv.status == "paid" and gl.balance("2310") == 0
    po = o2c.payout("PYO-1", date(2024, 12, 2))
    assert gl.balance("1050") == 0 and len(po.payments) == 2


def test_return_credit_refund_and_chargeback():
    gl, o2c = shop()
    o2c.place_order(o2c.new_order("SO-1", D, "CUS-100001", {"RJK-4001-M": 2}), "RNO")
    inv = o2c.fulfill("SO-1", D, n=1)
    o2c.payout("PYO-1", date(2024, 12, 2))
    o2c.authorize_return("RMA-1", date(2024, 12, 5), "INV-1", {1: 1}, "wrong size")
    with pytest.raises(ValueError):
        o2c.authorize_return("RMA-2", date(2024, 12, 5), "INV-1", {1: 2})
    o2c.receive_return("RMA-1", date(2024, 12, 9))
    cm = o2c.credit_memo("CM-1", "RMA-1", date(2024, 12, 9))
    assert inv.balance_due == -cm.total
    o2c.refund("RF-1", date(2024, 12, 9), "INV-1")
    assert inv.balance_due == 0
    assert o2c.reconcile(date(2024, 12, 31))["difference"] == 0
    po = o2c.payout("PYO-2", date(2024, 12, 10))
    assert po.net == -cm.total                          # a refund with nothing to pay out
    o2c.place_order(o2c.new_order("SO-2", D, "CUS-100002", {"PCK-3001": 1}), "DEN")
    o2c.fulfill("SO-2", D, n=2)
    cb = o2c.chargeback("CB-1", date(2024, 12, 20), "PMT-2", "fraud")
    assert gl.balance("6650") == cb.amount + cb.fee
    o2c.resolve_chargeback("CB-1", date(2025, 1, 10), won=True)
    assert gl.balance("6650") == cb.fee


def test_cash_application_dunning_writeoff_aging_tax():
    gl, o2c = shop()
    for n, day in enumerate([date(2024, 9, 2), date(2024, 10, 1), date(2024, 11, 1)], 1):
        o2c.place_order(o2c.new_order(f"SO-W{n}", day, "CUS-W001", {"PCK-3002": 24}), "DEN")
        o2c.ship(f"SHP-{n}", f"SO-W{n}", day)
        o2c.invoice(f"INV-{n}", f"SHP-{n}")
    paid = o2c.apply_cash("RCPT-1", date(2024, 11, 20), "CUS-W001", 1000)
    assert paid[0].invoice.invoice_id == "INV-1" and len(paid) == 2
    dl = o2c.dunning_list(date(2024, 12, 31))
    assert set(dl.dunning_level) >= {"1 friendly reminder"}
    aging = o2c.aging_report(date(2024, 12, 31))
    assert abs(aging.total.sum() - float(o2c.reconcile(date(2024, 12, 31))["general_ledger"])) < 0.01
    o2c.book_allowance(date(2024, 12, 31))
    assert gl.balance("1190") != 0
    o2c.write_off("WO-1", "INV-2", date(2024, 12, 31), "shop closed")
    assert o2c.invoices["INV-2"].status == "written_off"
    assert o2c.reconcile(date(2024, 12, 31))["difference"] == 0
    stmt = o2c.customer_statement("CUS-W001", date(2024, 10, 1), date(2024, 12, 31))
    assert stmt.balance.iloc[-1] == pytest.approx(float(o2c.invoices["INV-3"].balance_due))
    o2c.place_order(o2c.new_order("SO-1", D, "CUS-100001", {"TNT-1001": 1}), "RNO")
    o2c.fulfill("SO-1", D, n=9)
    tax = o2c.sales_tax_report(date(2024, 11, 1), date(2024, 11, 30))
    assert tax.net_tax.sum() == pytest.approx(float(gl.balance("2200")))
    frames = to_frames(o2c)
    assert {"credit_memo", "write_off", "order_log"} <= set(frames)


def test_customer_helpers_and_log():
    gl, o2c = shop()
    o2c.update_customer("CUS-100001", "agent.lee", D, email="new@example.com")
    assert o2c.customer_log[0]["field"] == "email"
    assert mask_email("Maya.Chen@Example.com") == "m***@example.com"
    df = customers_frame(web_customers(5) + [Customer("CUS-9", "X", "web", "CA", email=web_customers(1)[0].email.upper())])
    assert len(duplicate_customers(df)) >= 2

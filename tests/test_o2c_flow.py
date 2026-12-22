from datetime import date
from decimal import Decimal

import pytest

from erp_gl import Ledger
from erp_o2c import Customer, OrderToCash, Product, is_valid_gtin, tax_rate, to_frames
from erp_o2c.sample_data import (catalog, new_pinecrest, sample_orders, black_friday, thanksgiving,
                                 pinecrest_chart)


def make_o2c():
    o2c = OrderToCash(Ledger())
    o2c.add_product(Product("JKT-1", "Down jacket, M", "Insulation", "74.00", "189.00", tax_code="clothing"))
    o2c.add_customer(Customer("CUS-1", "Ana Ruiz", "web", "CA"))
    o2c.add_customer(Customer("CUS-W1", "Trail Shop", "wholesale", "UT", terms_days=30, tax_exempt=True,
                              discount_pct=Decimal("0.02"), discount_days=10))
    o2c.receive_stock("JKT-1", "DEN", 10, on=date(2024, 11, 1))
    return o2c


def test_web_order_full_cycle_posts_and_clears():
    o2c = make_o2c()
    order = o2c.new_order("SO-1", date(2024, 11, 29), "CUS-1", {"JKT-1": 2})
    o2c.place_order(order, "DEN")
    assert o2c.available("JKT-1", "DEN") == 8
    inv = o2c.fulfill("SO-1", date(2024, 11, 30), "DEN", 1)
    assert inv.merchandise == Decimal("378.00")
    assert inv.shipping == Decimal("0.00")           # free shipping from $99
    assert inv.tax == Decimal("27.41")               # California 7.25%
    assert o2c.gl.balance("1050") == inv.total       # waiting for the processor
    po = o2c.payout("PYO-1", date(2024, 12, 2))
    assert po.fees == Decimal("12.06")
    assert o2c.gl.balance("1050") == Decimal("0.00")
    assert o2c.gl.balance("5000") == Decimal("148.00")
    assert o2c.reconcile(date(2024, 12, 31))["difference"] == 0


def test_backorder_when_stock_runs_out():
    o2c = make_o2c()
    o2c.place_order(o2c.new_order("SO-1", date(2024, 11, 29), "CUS-1", {"JKT-1": 7}), "DEN")
    o2 = o2c.place_order(o2c.new_order("SO-2", date(2024, 11, 29), "CUS-1", {"JKT-1": 5}), "DEN")
    assert o2.lines[0].qty_reserved == 3 and o2.lines[0].qty_backordered == 2
    with pytest.raises(ValueError):
        o2c.place_order(o2c.new_order("SO-2", date(2024, 11, 29), "CUS-1", {"JKT-1": 1}), "DEN")


def test_wholesale_terms_discount_and_no_tax():
    o2c = make_o2c()
    o2c.place_order(o2c.new_order("SO-W1", date(2024, 3, 1), "CUS-W1", {"JKT-1": 6}), "DEN")
    o2c.ship("SHP-1", "SO-W1", date(2024, 3, 2), "DEN")
    inv = o2c.invoice("INV-1", "SHP-1")
    assert inv.tax == 0 and inv.merchandise == Decimal("623.70")   # 55% of list
    assert len(o2c.ar_open_items(date(2024, 3, 31))) == 1
    pay = o2c.receive_payment("PMT-1", date(2024, 3, 10), "INV-1", method="ach")
    assert pay.discount == Decimal("12.47") and inv.status == "paid"
    assert o2c.gl.balance("1100") == Decimal("0.00")
    frames = to_frames(o2c)
    assert set(frames) >= {"order_header", "invoice_line", "payment"}


def test_tax_rules():
    assert tax_rate("PA", "clothing") == 0
    assert tax_rate("NY", "clothing", Decimal("99")) == 0
    assert tax_rate("NY", "clothing", Decimal("189")) == Decimal("0.04")
    assert tax_rate("OR") == 0
    assert tax_rate("CA", exempt=True) == 0


def test_sample_data():
    assert len(catalog()) == 42
    assert all(is_valid_gtin(p.gtin) for p in catalog())
    assert thanksgiving(2024) == date(2024, 11, 28) and black_friday(2024) == date(2024, 11, 29)
    oh, ol = sample_orders("2024-11-01", "2024-11-30")
    assert oh.order_id.is_unique and set(ol.order_id) == set(oh.order_id)
    daily = oh[oh.channel == "web"].groupby("order_date").size()
    assert daily.idxmax() == pd_ts(black_friday(2024))
    gl, o2c = new_pinecrest()
    tb = gl.trial_balance()
    assert tb.debit.sum() == tb.credit.sum()
    assert "1050" in pinecrest_chart()


def pd_ts(d):
    import pandas as pd
    return pd.Timestamp(d)

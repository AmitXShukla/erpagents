from erp_gl import Ledger
from erp_p2p import ProcureToPay, is_valid_gtin, unspsc_levels
from erp_p2p.sample_data import (SUPPLIERS, cedar_valley_chart, item_master, items_frame,
                                 preferred_supplier, unspsc_codes, weekly_usage_and_orders)


def test_item_master_is_consistent():
    items = item_master()
    codes = set(unspsc_codes().code)
    sup_ids = {s.supplier_id for s in SUPPLIERS}
    assert len({i.item_id for i in items}) == len(items)
    for it in items:
        assert is_valid_gtin(it.gtin)
        assert set(unspsc_levels(it.unspsc).values()) <= codes
        assert preferred_supplier()[it.item_id] in sup_ids
    eq = items_frame().query("category == 'Equipment'")
    assert (eq.account == "1500").all()


def test_cedar_valley_chart_has_p2p_accounts():
    chart = cedar_valley_chart()
    p2p = ProcureToPay(Ledger(chart=chart))
    assert len(p2p.gl.chart) == len(chart)   # nothing missing, nothing added


def test_toilet_paper_panic_is_in_orders_not_usage():
    w = weekly_usage_and_orders("ITM-10001", 420).set_index("week")
    used = w.loc["2020"].used.sum() / w.loc["2019"].used.sum()
    ordered = w.loc["2020"].ordered.sum() / w.loc["2019"].ordered.sum()
    assert used < 1.10 < 1.20 < ordered

from datetime import date

import pytest

from erp_p2p.sample_data import new_cedar_valley
from erp_p2p.simulate import load_csv, post_to_ledger, simulate_cedar_valley


@pytest.fixture(scope="module")
def sim():
    return simulate_cedar_valley(start="2019-01-07", end="2020-12-28", seed=1)


def test_tables_link_up(sim):
    t = sim.tables
    assert set(t["po_line"].po_id) <= set(t["po_header"].po_id)
    assert set(t["receipt_header"].po_id) <= set(t["po_header"].po_id)
    assert set(t["voucher_header"].po_id) <= set(t["po_header"].po_id)
    assert set(t["payment"].voucher_id) <= set(t["voucher_header"].voucher_id)
    assert (t["msr_line"].qty_issued <= t["msr_line"].qty).all()
    assert (t["stock_weekly"].on_hand >= 0).all()


def test_panic_shows_in_requests_not_usage(sim):
    t = sim.tables
    use = t["usage"].query("item_id == 'ITM-10001'").set_index("week").used.resample("MS").sum()
    asked = (t["msr_line"].merge(t["msr_header"], on="msr_id").query("item_id == 'ITM-10001'")
             .set_index("msr_date").qty.resample("MS").sum())
    assert asked["2020-03"].iloc[0] / use["2020-03"].iloc[0] > 1.5
    assert asked["2019-03"].iloc[0] / use["2019-03"].iloc[0] < 1.2


def test_ledger_agrees_with_documents(sim, tmp_path):
    gl, _ = new_cedar_valley(opening_date=date(2019, 1, 1))
    post_to_ledger(sim, gl)
    tb = gl.trial_balance()
    assert round(tb.debit.sum(), 2) == round(tb.credit.sum(), 2)
    t = sim.tables
    vh = t["voucher_header"].query("~is_duplicate")
    paid = t["payment"].merge(vh[["voucher_id"]], on="voucher_id")
    open_ap = vh.total.sum() - (paid.amount + paid.discount).sum()
    assert float(gl.balance("2000")) == pytest.approx(open_ap, abs=0.05)
    assert float(gl.balance("1220")) >= 0
    sim.save_csv(tmp_path)
    again = load_csv(tmp_path)
    assert again["po_header"].shape == t["po_header"].shape


def test_database_load_sqlite(sim, tmp_path):
    from erp_p2p.db import get_engine, load_simulation, query
    engine = get_engine(f"sqlite:///{tmp_path / 'cv.db'}")
    loaded = load_simulation(sim, engine)
    assert loaded.rows.sum() > 0
    n = query(engine, "SELECT COUNT(*) AS n FROM po_header").n.iloc[0]
    assert n == len(sim["po_header"])
    orphans = query(engine, """SELECT COUNT(*) AS n FROM receipt_header r
                               LEFT JOIN po_header p ON p.po_id = r.po_id WHERE p.po_id IS NULL""")
    assert orphans.n.iloc[0] == 0

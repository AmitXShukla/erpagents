from datetime import date

from erp_o2c.simulate import build_ledger, simulate_pinecrest, us_holidays


def test_short_simulation_is_consistent_and_repeatable():
    a = simulate_pinecrest(end="2023-02-28")
    b = simulate_pinecrest(end="2023-02-28")
    oh, ol = a["order_header"], a["order_line"]
    assert len(oh) == len(b["order_header"]) and oh.total.sum() == b["order_header"].total.sum()
    assert oh.order_id.is_unique and set(ol.order_id) <= set(oh.order_id)
    assert (ol.qty_cancelled <= ol.qty).all()
    shipped = oh[oh.ship_date.notna()]
    assert (shipped.ship_date >= shipped.order_date).all()
    assert (shipped.delivery_date > shipped.ship_date).all()
    w = a["weather"]
    assert set(w.region) == {"West", "Mountain", "Midwest", "South", "Northeast"}
    assert not w[w.snow].empty and (w[w.snow].temp_f < 33).all()
    gl = build_ledger(a)
    tb = gl.trial_balance()
    assert round(tb.debit.sum() - tb.credit.sum(), 2) == 0


def test_holidays():
    h = us_holidays(2024)
    assert h[date(2024, 11, 28)] == "Thanksgiving" and h[date(2024, 5, 27)] == "Memorial Day"


def test_database_load_sqlite(tmp_path):
    from erp_o2c.db import get_engine, load_simulation, query
    sim = simulate_pinecrest(end="2023-01-31")
    engine = get_engine(f"sqlite:///{tmp_path / 'p.db'}")
    loaded = load_simulation(sim, engine)
    assert set(loaded.table) >= {"order_header", "order_line", "weather"}
    n = query(engine, "SELECT COUNT(*) AS n FROM order_header").n.iloc[0]
    assert n == len(sim["order_header"])
    j = query(engine, "SELECT COUNT(*) AS n FROM order_line l JOIN order_header h ON h.order_id = l.order_id")
    assert j.n.iloc[0] == len(sim["order_line"])

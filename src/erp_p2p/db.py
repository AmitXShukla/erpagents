"""Put the procure to pay tables in a real database: SQLite or Postgres.

We use SQLAlchemy, the same data layer as book 1, so one URL decides the
database:

    sqlite:///cedar_valley.db                                      a file
    postgresql+psycopg://p2p:p2p@localhost:5432/cedarvalley        a server

Set the environment variable P2P_DATABASE_URL to choose the database
without touching the code. The general ledger can live in the same
database: erp_gl.db.save_ledger writes book 1's journal tables.
"""

from __future__ import annotations

import os

import pandas as pd
from sqlalchemy import create_engine, event, inspect, text

DEFAULT_URL = "sqlite:///cedar_valley.db"

# Primary key of every table, and the foreign keys we check.
PRIMARY_KEYS = {
    "items": ["item_id"],
    "suppliers": ["supplier_id"],
    "msr_header": ["msr_id"],
    "msr_line": ["msr_id", "line_no"],
    "requisition_header": ["req_id"],
    "requisition_line": ["req_id", "line_no"],
    "po_header": ["po_id"],
    "po_line": ["po_id", "line_no"],
    "receipt_header": ["receipt_id"],
    "receipt_line": ["receipt_id", "line_no"],
    "voucher_header": ["voucher_id"],
    "voucher_line": ["voucher_id", "line_no"],
    "payment": ["payment_id"],
    "stock_weekly": ["week", "item_id"],
    "opening_stock": ["item_id"],
}
FOREIGN_KEYS = [
    # (table, columns, parent table, parent columns)
    ("msr_line", ["msr_id"], "msr_header", ["msr_id"]),
    ("msr_line", ["item_id"], "items", ["item_id"]),
    ("requisition_line", ["req_id"], "requisition_header", ["req_id"]),
    ("po_header", ["supplier_id"], "suppliers", ["supplier_id"]),
    ("po_line", ["po_id"], "po_header", ["po_id"]),
    ("po_line", ["item_id"], "items", ["item_id"]),
    ("receipt_header", ["po_id"], "po_header", ["po_id"]),
    ("receipt_line", ["receipt_id"], "receipt_header", ["receipt_id"]),
    ("receipt_line", ["po_id", "po_line"], "po_line", ["po_id", "line_no"]),
    ("voucher_header", ["po_id"], "po_header", ["po_id"]),
    ("voucher_header", ["supplier_id"], "suppliers", ["supplier_id"]),
    ("voucher_line", ["voucher_id"], "voucher_header", ["voucher_id"]),
    ("payment", ["voucher_id"], "voucher_header", ["voucher_id"]),
]
LOAD_ORDER = ["items", "suppliers", "usage", "opening_stock", "stock_weekly",
              "msr_header", "msr_line", "requisition_header", "requisition_line",
              "po_header", "po_line", "receipt_header", "receipt_line",
              "voucher_header", "voucher_line", "payment"]


def get_engine(url: str | None = None, echo: bool = False):
    url = url or os.environ.get("P2P_DATABASE_URL", DEFAULT_URL)
    engine = create_engine(url, echo=echo)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_con, _record):
            dbapi_con.execute("PRAGMA foreign_keys = ON")
    return engine


def load_simulation(sim, engine, tables=None) -> pd.DataFrame:
    """Write the simulation's tables into the database (replacing old
    copies), then add primary keys and, on Postgres, foreign keys.
    Returns a small table of what was loaded."""
    t = sim.tables if hasattr(sim, "tables") else sim
    names = [n for n in LOAD_ORDER if n in t and (tables is None or n in tables)]
    with engine.begin() as con:
        # drop children first so foreign keys do not block the drop
        for name in reversed(names):
            if inspect(con).has_table(name):
                con.execute(text(f'DROP TABLE "{name}"' +
                                 (" CASCADE" if engine.dialect.name == "postgresql" else "")))
    rows = []
    for name in names:
        df = t[name]
        # one INSERT carries many rows, but databases limit the number of values per INSERT
        chunk = max(1, min(5000, 30000 // max(1, df.shape[1])))
        df.to_sql(name, engine, index=False, chunksize=chunk, method="multi")
        rows.append({"table": name, "rows": len(df), "columns": df.shape[1]})
    with engine.begin() as con:
        for name in names:
            pk = PRIMARY_KEYS.get(name)
            if not pk:
                continue
            cols = ", ".join(f'"{c}"' for c in pk)
            if engine.dialect.name == "postgresql":
                con.execute(text(f'ALTER TABLE "{name}" ADD PRIMARY KEY ({cols})'))
            else:   # SQLite cannot add a primary key later; a unique index does the same job
                con.execute(text(f'CREATE UNIQUE INDEX "pk_{name}" ON "{name}" ({cols})'))
        if engine.dialect.name == "postgresql":
            for i, (child, ccols, parent, pcols) in enumerate(FOREIGN_KEYS):
                if child in names and parent in names:
                    c = ", ".join(f'"{x}"' for x in ccols)
                    p = ", ".join(f'"{x}"' for x in pcols)
                    con.execute(text(f'ALTER TABLE "{child}" ADD CONSTRAINT "fk_{child}_{i}" '
                                     f'FOREIGN KEY ({c}) REFERENCES "{parent}" ({p})'))
    return pd.DataFrame(rows)


def query(engine, sql: str, **params) -> pd.DataFrame:
    """Run a SELECT and return the result as a DataFrame."""
    with engine.connect() as con:
        return pd.read_sql(text(sql), con, params=params)


def ensure_loaded(engine, seed: int = 2020) -> bool:
    """Load the standard simulation (simulate_cedar_valley(seed=seed)) into
    the database unless it is already there. Returns True if it loaded.

    Chapters call this so that each one can run on its own, but the slow
    load happens only once per database."""
    from .simulate import simulate_cedar_valley
    try:
        info = query(engine, "SELECT seed, po_rows FROM dataset_info")
        n = query(engine, "SELECT COUNT(*) AS n FROM po_header").n.iloc[0]
        if len(info) and int(info.seed.iloc[0]) == seed and int(info.po_rows.iloc[0]) == int(n):
            return False
    except Exception:
        pass
    sim = simulate_cedar_valley(seed=seed)
    load_simulation(sim, engine)
    pd.DataFrame({"seed": [seed], "po_rows": [len(sim["po_header"])]}).to_sql(
        "dataset_info", engine, index=False, if_exists="replace")
    return True

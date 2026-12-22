"""Put the order to cash tables in a real database: SQLite or Postgres.

We use SQLAlchemy, the same data layer as book 1, so one URL decides the
database:

    sqlite:///pinecrest.db                                      a file
    postgresql+psycopg://o2c:o2c@localhost:5432/pinecrest       a server

Set the environment variable O2C_DATABASE_URL to choose the database
without touching the code. The general ledger can live in the same
database: erp_gl.db.save_ledger writes book 1's journal tables.
"""

from __future__ import annotations

import os

import pandas as pd
from sqlalchemy import create_engine, event, inspect, text

DEFAULT_URL = "sqlite:///pinecrest.db"

# Primary key of every table, and the foreign keys we check.
PRIMARY_KEYS = {
    "calendar": ["date"],
    "weather": ["date", "region"],
    "products": ["sku"],
    "customers": ["customer_id"],
    "wholesale_customers": ["customer_id"],
    "order_header": ["order_id"],
    "order_line": ["order_id", "line_no"],
    "shipments": ["order_id"],
    "payments": ["payment_id"],
    "returns": ["rma_id"],
    "chargebacks": ["chargeback_id"],
    "wholesale_invoices": ["invoice_id"],
    "purchase_receipts": ["po_id"],
    "opening_stock": ["sku", "location"],
    "stock_weekly": ["week", "sku", "location"],
    "web_funnel": ["date", "device"],
    "marketing": ["month", "channel"],
}
FOREIGN_KEYS = [
    # (table, columns, parent table, parent columns)
    ("order_line", ["order_id"], "order_header", ["order_id"]),
    ("order_line", ["sku"], "products", ["sku"]),
    ("shipments", ["order_id"], "order_header", ["order_id"]),
    ("payments", ["order_id"], "order_header", ["order_id"]),
    ("returns", ["order_id", "line_no"], "order_line", ["order_id", "line_no"]),
    ("chargebacks", ["order_id"], "order_header", ["order_id"]),
    ("wholesale_invoices", ["order_id"], "order_header", ["order_id"]),
    ("wholesale_invoices", ["customer_id"], "wholesale_customers", ["customer_id"]),
    ("purchase_receipts", ["sku"], "products", ["sku"]),
    ("stock_weekly", ["sku"], "products", ["sku"]),
]
LOAD_ORDER = ["calendar", "weather", "local_events", "products", "customers", "wholesale_customers",
              "order_header", "order_line", "shipments", "payments", "returns", "chargebacks",
              "wholesale_invoices", "purchase_receipts", "opening_stock", "stock_weekly",
              "web_funnel", "marketing"]


def get_engine(url: str | None = None, echo: bool = False):
    url = url or os.environ.get("O2C_DATABASE_URL", DEFAULT_URL)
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
        for name in reversed(names):          # children first, so foreign keys do not block the drop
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
        for name, col in (("order_header", "customer_id"), ("order_header", "order_date"),
                          ("order_line", "sku")):
            if name in names:
                con.execute(text(f'CREATE INDEX "ix_{name}_{col}" ON "{name}" ("{col}")'))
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


def ensure_loaded(engine, seed: int = 2023) -> bool:
    """Load the standard simulation (seed 2023) into the database unless it
    is already there. Returns True if it loaded.

    Chapters call this so that each one can run on its own, but the slow
    load happens only once per database. The simulation itself is cached
    in pinecrest_sim.pkl next to the chapter (see simulate.cached_simulation)."""
    from .simulate import cached_simulation
    try:
        info = query(engine, "SELECT seed, order_rows FROM dataset_info")
        n = query(engine, "SELECT COUNT(*) AS n FROM order_header").n.iloc[0]
        if len(info) and int(info.seed.iloc[0]) == seed and int(info.order_rows.iloc[0]) == int(n):
            return False
    except Exception:
        pass
    sim = cached_simulation(seed=seed)
    load_simulation(sim, engine)
    pd.DataFrame({"seed": [seed], "order_rows": [len(sim["order_header"])]}).to_sql(
        "dataset_info", engine, index=False, if_exists="replace")
    return True

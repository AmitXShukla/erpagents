"""A reporting database for the agents, and safe, read-only SQL.

Agents should never touch the live ERP tables directly. We copy the data
they may read into a **reporting database**, open it **read-only**, and
check every SQL statement before it runs:

- only one statement, and it must be a SELECT (or WITH ... SELECT);
- only tables from an allow-list;
- a row limit is always added;
- a time limit stops slow queries (Postgres).

The database is SQLite by default (a file next to the chapter), or
Postgres when AGENT_DATABASE_URL is set, like
postgresql+psycopg://agents:agents@localhost:5432/pinecrest
"""

from __future__ import annotations

import os
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
import sqlglot
from sqlalchemy import Date, create_engine, inspect, text
from sqlglot import exp

from .tools import tool

DATASET_VERSION = "pinecrest-2026-01 v1"
DEFAULT_URL = "sqlite:///pinecrest_agents.db"

# table name -> what it holds (used in schema cards for the model)
REPORTING_TABLES = {
    "account": "Chart of accounts: account number, name and type (asset, liability, equity, revenue, expense).",
    "journal_line": "Every posted journal line: entry_id, date, period, source module, reference, account, debit, credit.",
    "budget": "Monthly budget by account (period like 2026-01, amount on the account's normal side).",
    "customer": "Customers: web shoppers and six wholesale shops, with terms, credit limit and status (no emails).",
    "product": "The 42 products: sku, name, category, unit cost and list price.",
    "order_header": "Sales orders: order_id, order_date, customer, channel (web or wholesale), location, status.",
    "order_line": "Sales order lines: sku, qty, unit price, amount, and reserved, shipped and backordered quantities.",
    "invoice_header": "Customer invoices: invoice_id, invoice_date, order, customer, merchandise, shipping, tax, total, due date, amount paid.",
    "invoice_line": "Customer invoice lines: sku, qty, unit price, amount, tax.",
    "customer_payment": "Money received from customers (card captures and wholesale ACH payments).",
    "payout": "Card processor payouts: gross, fees, net.",
    "supplier": "Suppliers: id, name, city, state, payment terms, early payment discount, status, category.",
    "po_header": "Purchase orders to suppliers: po_id, po_date, supplier_id, buyer, status, total.",
    "po_line": "Purchase order lines: item_id (the sku), qty, unit price, location, qty received, qty invoiced.",
    "receipt_header": "Goods receipts: receipt_id, receipt_date, po_id.",
    "receipt_line": "Goods receipt lines: po_id, po_line, qty, value.",
    "voucher_header": "Supplier invoices (vouchers): voucher_id, the supplier's invoice_no, invoice_date, supplier_id, po_id, total, due date, status.",
    "voucher_line": "Supplier invoice lines: po_line, qty, unit price, amount.",
    "supplier_payment": "Payments to suppliers: payment_id (payment run and counter), payment_date, voucher_id, amount, discount.",
}


def get_engine(url: str | None = None, echo: bool = False):
    """AGENT_DATABASE_URL if set, else a SQLite file in the current folder."""
    url = url or os.environ.get("AGENT_DATABASE_URL", DEFAULT_URL)
    return create_engine(url, echo=echo)


def _clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Decimals become floats and dates become plain dates, so SQL works the same on both databases."""
    df = df.copy()
    dtypes = {}
    for col in df.columns:
        sample = df[col].dropna()
        if sample.empty:
            continue
        first = sample.iloc[0]
        if isinstance(first, Decimal):
            df[col] = df[col].map(lambda v: None if v is None else float(v))
        elif isinstance(first, (pd.Timestamp, datetime)):
            df[col] = pd.to_datetime(df[col]).dt.date
            dtypes[col] = Date()
        elif isinstance(first, date):
            dtypes[col] = Date()
    return df, dtypes


def reporting_frames(erp) -> dict[str, pd.DataFrame]:
    """The tables an agent may read, built from the three modules."""
    from erp_o2c import to_frames as o2c_frames
    from erp_p2p import to_frames as p2p_frames

    o = o2c_frames(erp.o2c)
    p = p2p_frames(erp.p2p)
    gl = erp.gl
    accounts = pd.DataFrame([{"account": a.number, "name": a.name, "type": a.type.value}
                             for a in gl.chart.values()]).sort_values("account")
    lines = gl.lines_frame().rename(columns={"date": "entry_date"})
    lines = lines.drop(columns=["account_name", "account_type"], errors="ignore")
    suppliers = pd.DataFrame([{"supplier_id": s.supplier_id, "name": s.name, "city": s.city, "state": s.state,
                               "terms_days": s.payment_terms_days, "discount_pct": float(s.discount_pct),
                               "discount_days": s.discount_days, "status": s.status, "category": s.category}
                              for s in erp.p2p.suppliers.values()])
    frames = {
        "account": accounts, "journal_line": lines, "budget": erp.budget.copy(),
        "customer": o["customer"], "product": o["product"], "order_header": o["order_header"],
        "order_line": o["order_line"], "invoice_header": o["invoice_header"], "invoice_line": o["invoice_line"],
        "customer_payment": o["payment"], "payout": o["payout"], "supplier": suppliers,
        "po_header": p["po_header"], "po_line": p["po_line"], "receipt_header": p["receipt_header"],
        "receipt_line": p["receipt_line"], "voucher_header": p["voucher_header"],
        "voucher_line": p["voucher_line"], "supplier_payment": p["payment"],
    }
    return frames


def export_erp(erp, engine) -> pd.DataFrame:
    """Copy the reporting tables into the database (replacing them). Returns row counts."""
    counts = []
    with engine.begin() as con:
        for name, df in reporting_frames(erp).items():
            clean, dtypes = _clean(df)
            clean.to_sql(name, con, if_exists="replace", index=False, dtype=dtypes, chunksize=2000)
            counts.append((name, len(clean)))
        pd.DataFrame([{"dataset": DATASET_VERSION}]).to_sql("dataset_info", con, if_exists="replace", index=False)
    return pd.DataFrame(counts, columns=["table", "rows"])


def ensure_exported(engine, erp=None) -> bool:
    """Export once per database. Returns True if it exported, False if the data was already there."""
    try:
        with engine.connect() as con:
            if con.execute(text("SELECT dataset FROM dataset_info")).scalar() == DATASET_VERSION:
                return False
    except Exception:
        pass
    if erp is None:
        from .company import build_pinecrest
        erp = build_pinecrest()
    export_erp(erp, engine)
    return True


def readonly_engine(url: str | None = None, timeout_ms: int = 5000):
    """Open the same database so that it cannot be changed.

    SQLite: the file is opened with mode=ro. Postgres: every transaction is
    read-only and each statement may run at most timeout_ms milliseconds.
    In production you would also log in as a database user that only has
    SELECT rights (chapter 7 shows the SQL for that).
    """
    url = url or os.environ.get("AGENT_DATABASE_URL", DEFAULT_URL)
    if url.startswith("sqlite"):
        path = url.split("///", 1)[1]
        full = Path(path).resolve()
        return create_engine(f"sqlite:///file:{full}?mode=ro&uri=true",
                             connect_args={"uri": True})
    return create_engine(url, connect_args={
        "options": f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}"})


def dialect_of(engine) -> str:
    return "postgres" if engine.dialect.name.startswith("postgres") else "sqlite"


class UnsafeSQLError(ValueError):
    """The statement is not a single SELECT on allowed tables."""


class SQLGuard:
    """Checks a SQL statement before it runs. Uses sqlglot to parse the SQL,
    so a trick like a second statement after a semicolon is caught."""

    FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
                 exp.Merge, exp.TruncateTable, exp.Pragma) if hasattr(exp, "Pragma") else \
                (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
                 exp.Merge, exp.TruncateTable)

    def __init__(self, allowed_tables=REPORTING_TABLES, max_rows: int = 200, dialect: str = "sqlite"):
        self.allowed = {t.lower() for t in allowed_tables}
        self.max_rows = max_rows
        self.dialect = dialect

    def check(self, sql: str) -> str:
        """Return a safe version of the statement (with a LIMIT), or raise UnsafeSQLError."""
        try:
            statements = [s for s in sqlglot.parse(sql, read=self.dialect) if s is not None]
        except sqlglot.errors.ParseError as e:
            raise UnsafeSQLError(f"The SQL could not be parsed: {str(e).splitlines()[0]}")
        if len(statements) != 1:
            raise UnsafeSQLError(f"Exactly one statement is allowed, got {len(statements)}.")
        tree = statements[0]
        if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            raise UnsafeSQLError(f"Only SELECT statements are allowed, got {tree.key.upper()}.")
        for node in tree.walk():
            node = node[0] if isinstance(node, tuple) else node
            if isinstance(node, self.FORBIDDEN):
                raise UnsafeSQLError(f"{node.key.upper()} is not allowed.")
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
        bad = sorted(tables - self.allowed)
        if bad:
            raise UnsafeSQLError(f"Table(s) not allowed: {', '.join(bad)}.")
        limit = tree.args.get("limit")
        if limit is None or not isinstance(limit.expression, exp.Literal) \
                or int(limit.expression.name) > self.max_rows:
            tree = tree.limit(self.max_rows)
        return tree.sql(dialect=self.dialect)


def run_select(engine, sql: str, guard: SQLGuard | None = None) -> pd.DataFrame:
    """Check the statement with the guard, then run it."""
    guard = guard or SQLGuard(dialect=dialect_of(engine))
    safe = guard.check(sql)
    with engine.connect() as con:
        return pd.read_sql(text(safe), con)


def schema_card(engine, tables=None, with_types: bool = True) -> str:
    """A short text description of the tables, for the model's instructions."""
    insp = inspect(engine)
    names = tables or [t for t in REPORTING_TABLES if insp.has_table(t)]
    lines = []
    for t in names:
        cols = insp.get_columns(t)
        col_text = ", ".join(f"{c['name']} {str(c['type']).lower()}" if with_types else c["name"] for c in cols)
        lines.append(f"- {t}: {REPORTING_TABLES.get(t, '')} Columns: {col_text}.")
    return "\n".join(lines)


def sql_tools(engine, guard: SQLGuard | None = None):
    """Three tools for a text-to-SQL agent: list tables, describe one, run a checked SELECT."""
    guard = guard or SQLGuard(dialect=dialect_of(engine))

    @tool(keywords=("tables", "database", "schema"))
    def list_tables() -> list[dict]:
        """List the tables in Pinecrest's reporting database with a one-line description of each."""
        insp = inspect(engine)
        return [{"table": t, "description": d} for t, d in REPORTING_TABLES.items() if insp.has_table(t)]

    @tool(keywords=("columns", "table", "describe", "schema"))
    def describe_table(table: str) -> dict:
        """The columns of one table in the reporting database.

        Args:
            table: The table name, like voucher_header.
        """
        if table.lower() not in guard.allowed:
            raise ValueError(f"Table {table} is not available.")
        cols = inspect(engine).get_columns(table)
        return {"table": table, "description": REPORTING_TABLES.get(table, ""),
                "columns": [{"name": c["name"], "type": str(c["type"]).lower()} for c in cols]}

    @tool(keywords=("sql", "query", "select", "database", "count", "total", "how many", "list"))
    def run_sql(sql: str) -> pd.DataFrame:
        """Run one read-only SELECT statement on Pinecrest's reporting database and return the rows (at most 200).

        Args:
            sql: One SQL SELECT statement, like SELECT COUNT(*) AS n FROM voucher_header.
        """
        return run_select(engine, sql, guard)

    return [list_tables, describe_table, run_sql]

"""Saving the ledger in SQLite.

SQLite is a full SQL database that lives in one file. It comes with
Python, so there is nothing to install. Later in the book (chapter 12)
we move the same tables to Postgres.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path

from .accounts import Account, AccountType
from . import journal as _journal
from .journal import JournalEntry, JournalLine
from .ledger import Ledger

SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    number      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    type        TEXT NOT NULL CHECK (type IN ('asset','liability','equity','revenue','expense')),
    active      INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS fiscal_period (
    period      TEXT PRIMARY KEY,          -- like '2025-01'
    status      TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed'))
);

CREATE TABLE IF NOT EXISTS journal_header (
    entry_id    INTEGER PRIMARY KEY,
    entry_date  TEXT NOT NULL,
    period      TEXT NOT NULL REFERENCES fiscal_period(period),
    description TEXT NOT NULL,
    source      TEXT NOT NULL,
    reference   TEXT,
    status      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS journal_line (
    entry_id    INTEGER NOT NULL REFERENCES journal_header(entry_id),
    line_no     INTEGER NOT NULL,
    account     TEXT NOT NULL REFERENCES account(number),
    department  TEXT,
    location    TEXT,
    debit_cents  INTEGER NOT NULL DEFAULT 0 CHECK (debit_cents >= 0),
    credit_cents INTEGER NOT NULL DEFAULT 0 CHECK (credit_cents >= 0),
    memo        TEXT,
    PRIMARY KEY (entry_id, line_no)
);
"""


def to_cents(d: Decimal) -> int:
    return int(d * 100)


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def save_ledger(gl: Ledger, con: sqlite3.Connection) -> None:
    with con:  # one transaction: all or nothing
        con.executemany(
            "INSERT OR REPLACE INTO account VALUES (?,?,?,?)",
            [(a.number, a.name, a.type.value, int(a.active)) for a in gl.chart.values()],
        )
        periods = {gl.period_of(e.entry_date) for e in gl.entries}
        con.executemany(
            "INSERT OR REPLACE INTO fiscal_period VALUES (?,?)",
            [(p, "closed" if p in gl.closed_periods else "open") for p in sorted(periods)],
        )
        for e in gl.entries:
            con.execute(
                "INSERT OR REPLACE INTO journal_header VALUES (?,?,?,?,?,?,?)",
                (e.entry_id, e.entry_date.isoformat(), gl.period_of(e.entry_date),
                 e.description, e.source, e.reference, e.status),
            )
            con.executemany(
                "INSERT OR REPLACE INTO journal_line VALUES (?,?,?,?,?,?,?,?)",
                [(e.entry_id, i, l.account, l.department, l.location,
                  to_cents(l.debit), to_cents(l.credit), l.memo)
                 for i, l in enumerate(e.lines, start=1)],
            )


def load_ledger(con: sqlite3.Connection) -> Ledger:
    chart = {
        n: Account(n, name, AccountType(t), bool(a))
        for n, name, t, a in con.execute("SELECT number, name, type, active FROM account")
    }
    gl = Ledger(chart)
    headers = con.execute(
        "SELECT entry_id, entry_date, description, source, reference, status "
        "FROM journal_header ORDER BY entry_id").fetchall()
    for eid, d, desc, src, ref, status in headers:
        e = JournalEntry(date.fromisoformat(d), desc, source=src, reference=ref or "",
                         entry_id=eid, status=status)
        for acct, dept, loc, dc, cc, memo in con.execute(
                "SELECT account, department, location, debit_cents, credit_cents, memo "
                "FROM journal_line WHERE entry_id=? ORDER BY line_no", (eid,)):
            e.lines.append(JournalLine(acct, Decimal(dc) / 100, Decimal(cc) / 100,
                                       dept, loc, memo or ""))
        gl.entries.append(e)
    gl.closed_periods = {p for (p,) in con.execute(
        "SELECT period FROM fiscal_period WHERE status='closed'")}
    # Make sure new entries get ids after the ones we just loaded,
    # so saving again never overwrites an old entry.
    last_id = max((e.entry_id for e in gl.entries), default=0)
    _journal._next_id = _journal.count(max(last_id + 1, next(_journal._next_id)))
    return gl

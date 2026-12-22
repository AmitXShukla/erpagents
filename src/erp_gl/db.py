"""One data layer for SQLite and Postgres, built with SQLAlchemy.

The same Python classes describe our tables. SQLAlchemy turns them into
the right SQL for each database. To switch databases, we change one
string: the database URL.

    sqlite:///riverbend.db                       a file on your computer
    postgresql+psycopg://gl:gl@localhost/riverbend   a Postgres server

Set the environment variable GL_DATABASE_URL to choose the database
without touching the code.
"""

from __future__ import annotations

import os
from datetime import date
from decimal import Decimal

from sqlalchemy import (CheckConstraint, Date, ForeignKey, Integer, Numeric, String,
                        UniqueConstraint, create_engine, event, func, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from .accounts import Account as AccountDC, AccountType
from .journal import JournalEntry, JournalLine as JournalLineDC
from .ledger import Ledger

DEFAULT_URL = "sqlite:///riverbend.db"


def get_engine(url: str | None = None, echo: bool = False):
    url = url or os.environ.get("GL_DATABASE_URL", DEFAULT_URL)
    engine = create_engine(url, echo=echo)
    if engine.dialect.name == "sqlite":
        # SQLite only checks foreign keys when we ask it to, on every connection.
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_con, _record):
            dbapi_con.execute("PRAGMA foreign_keys = ON")
    return engine


class Base(DeclarativeBase):
    pass


class BusinessUnit(Base):
    __tablename__ = "business_unit"
    code: Mapped[str] = mapped_column(String(10), primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    currency: Mapped[str] = mapped_column(String(3), default="USD")


class Account(Base):
    __tablename__ = "account"
    number: Mapped[str] = mapped_column(String(10), primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    type: Mapped[str] = mapped_column(String(10))
    active: Mapped[bool] = mapped_column(default=True)
    __table_args__ = (CheckConstraint(
        "type IN ('asset','liability','equity','revenue','expense')", name="ck_account_type"),)


class FiscalPeriod(Base):
    __tablename__ = "fiscal_period"
    business_unit: Mapped[str] = mapped_column(ForeignKey("business_unit.code"), primary_key=True)
    period: Mapped[str] = mapped_column(String(7), primary_key=True)    # '2025-01'
    status: Mapped[str] = mapped_column(String(6), default="open")


class JournalHeader(Base):
    __tablename__ = "journal_header"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_unit: Mapped[str] = mapped_column(ForeignKey("business_unit.code"))
    entry_id: Mapped[int] = mapped_column(Integer)          # the id inside the unit's ledger
    entry_date: Mapped[date] = mapped_column(Date)
    period: Mapped[str] = mapped_column(String(7))
    description: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(20))
    reference: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(10))
    lines: Mapped[list["JournalLine"]] = relationship(back_populates="header",
                                                      cascade="all, delete-orphan",
                                                      order_by="JournalLine.line_no")
    __table_args__ = (UniqueConstraint("business_unit", "entry_id"),)


class JournalLine(Base):
    __tablename__ = "journal_line"
    header_id: Mapped[int] = mapped_column(ForeignKey("journal_header.id"), primary_key=True)
    line_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    account: Mapped[str] = mapped_column(ForeignKey("account.number"))
    department: Mapped[str | None] = mapped_column(String(10))
    location: Mapped[str | None] = mapped_column(String(10))
    debit: Mapped[Decimal] = mapped_column(Numeric(18, 2), default=Decimal("0"))
    credit: Mapped[Decimal] = mapped_column(Numeric(18, 2), default=Decimal("0"))
    memo: Mapped[str | None] = mapped_column(String(200))
    header: Mapped[JournalHeader] = relationship(back_populates="lines")
    __table_args__ = (
        CheckConstraint("debit >= 0 AND credit >= 0", name="ck_no_negative"),
        CheckConstraint("debit = 0 OR credit = 0", name="ck_one_side"),
    )


class Party(Base):
    __tablename__ = "party"
    party_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(10))      # customer or supplier


class ExchangeRate(Base):
    __tablename__ = "exchange_rate"
    rate_date: Mapped[date] = mapped_column(Date, primary_key=True)
    from_currency: Mapped[str] = mapped_column(String(3), primary_key=True)
    to_currency: Mapped[str] = mapped_column(String(3), primary_key=True)
    rate: Mapped[Decimal] = mapped_column(Numeric(18, 6))


def create_schema(engine, drop_first: bool = False) -> None:
    if drop_first:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def save_ledger(gl: Ledger, session: Session) -> int:
    """Write a ledger (accounts, periods, entries) into the database. Returns entries written."""
    if session.get(BusinessUnit, gl.business_unit) is None:
        session.add(BusinessUnit(code=gl.business_unit, name=gl.company, currency=gl.currency))
    for a in gl.chart.values():
        session.merge(Account(number=a.number, name=a.name, type=a.type.value, active=a.active))
    for p in sorted({gl.period_of(e.entry_date) for e in gl.entries}):
        session.merge(FiscalPeriod(business_unit=gl.business_unit, period=p,
                                   status="closed" if p in gl.closed_periods else "open"))
    session.flush()
    for e in gl.entries:
        h = JournalHeader(business_unit=gl.business_unit, entry_id=e.entry_id,
                          entry_date=e.entry_date, period=gl.period_of(e.entry_date),
                          description=e.description, source=e.source,
                          reference=e.reference, status=e.status)
        h.lines = [JournalLine(line_no=i, account=l.account, department=l.department,
                               location=l.location, debit=l.debit, credit=l.credit, memo=l.memo)
                   for i, l in enumerate(e.lines, start=1)]
        session.add(h)
    session.commit()
    return len(gl.entries)


def load_ledger(session: Session, business_unit: str = "US01") -> Ledger:
    bu = session.get(BusinessUnit, business_unit)
    chart = {a.number: AccountDC(a.number, a.name, AccountType(a.type), a.active)
             for a in session.scalars(select(Account))}
    gl = Ledger(chart, company=bu.name, business_unit=bu.code, currency=bu.currency)
    headers = session.scalars(select(JournalHeader)
                              .where(JournalHeader.business_unit == business_unit)
                              .order_by(JournalHeader.entry_id))
    for h in headers:
        e = JournalEntry(h.entry_date, h.description, source=h.source,
                         reference=h.reference or "", entry_id=h.entry_id, status=h.status)
        e.lines = [JournalLineDC(l.account, l.debit, l.credit, l.department, l.location, l.memo or "")
                   for l in h.lines]
        gl.entries.append(e)
    gl.closed_periods = set(session.scalars(
        select(FiscalPeriod.period).where(FiscalPeriod.business_unit == business_unit,
                                          FiscalPeriod.status == "closed")))
    return gl


def trial_balance_sql(session: Session, business_unit: str = "US01"):
    """The trial balance, computed by the database itself."""
    net = func.sum(JournalLine.debit - JournalLine.credit)
    stmt = (select(JournalLine.account, Account.name, net.label("net"))
            .join(JournalHeader).join(Account)
            .where(JournalHeader.business_unit == business_unit)
            .group_by(JournalLine.account, Account.name)
            .order_by(JournalLine.account))
    return session.execute(stmt).all()


def copy_database(src_url: str, dst_url: str) -> dict:
    """Move every table from one database to another, for example
    from the SQLite file of Part 1 to a new Postgres server."""
    src, dst = get_engine(src_url), get_engine(dst_url)
    create_schema(dst)
    counts = {}
    with src.connect() as s, dst.begin() as d:
        for table in Base.metadata.sorted_tables:      # parents before children
            rows = [dict(r._mapping) for r in s.execute(table.select())]
            if rows:
                d.execute(table.insert(), rows)
            counts[table.name] = len(rows)
        if dst.dialect.name == "postgresql" and counts.get("journal_header"):
            # we copied the ids ourselves, so tell Postgres where to continue counting
            d.exec_driver_sql("SELECT setval(pg_get_serial_sequence('journal_header','id'), "
                              "(SELECT max(id) FROM journal_header))")
    return counts

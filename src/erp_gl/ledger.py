"""The general ledger: a list of posted journal entries plus the
reports we can build from them (balances and the trial balance).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal

import pandas as pd

from .accounts import Account, AccountType, default_chart_of_accounts
from .journal import JournalEntry, money


class PeriodClosedError(ValueError):
    """Raised when someone tries to post into a closed period."""


class Ledger:
    def __init__(self, chart: dict[str, Account] | None = None, company="Riverbend Coffee Roasters",
                 business_unit="US01", currency="USD"):
        self.company = company
        self.business_unit = business_unit   # one ledger per business unit
        self.currency = currency             # the unit's own (functional) currency
        self.chart = chart if chart is not None else default_chart_of_accounts()
        self.entries: list[JournalEntry] = []
        self.closed_periods: set[str] = set()   # like "2025-01"

    # ---------- posting ----------
    @staticmethod
    def period_of(d: date) -> str:
        return f"{d.year}-{d.month:02d}"

    def post(self, entry: JournalEntry) -> JournalEntry:
        """Check an entry and add it to the ledger. This is our post_journal()."""
        if self.period_of(entry.entry_date) in self.closed_periods:
            raise PeriodClosedError(
                f"Period {self.period_of(entry.entry_date)} is closed."
            )
        entry.validate(self.chart)
        entry.status = "posted"
        self.entries.append(entry)
        return entry

    def reverse(self, entry: JournalEntry, on_date: date, reason: str = "") -> JournalEntry:
        """Cancel a posted entry by posting its mirror image. We never delete."""
        rev = JournalEntry(on_date, f"Reversal of {entry.entry_id}: {reason or entry.description}",
                           source=entry.source, reference=entry.reference)
        for l in entry.lines:
            dims = dict(department=l.department, location=l.location, memo=l.memo)
            if l.debit:
                rev.credit(l.account, l.debit, **dims)
            else:
                rev.debit(l.account, l.credit, **dims)
        return self.post(rev)

    # ---------- reading ----------
    def lines_frame(self) -> pd.DataFrame:
        """All posted lines as one flat table: one row per journal line."""
        rows = []
        for e in self.entries:
            for i, l in enumerate(e.lines, start=1):
                rows.append({
                    "business_unit": self.business_unit,
                    "entry_id": e.entry_id,
                    "line_no": i,
                    "date": pd.Timestamp(e.entry_date),
                    "period": self.period_of(e.entry_date),
                    "source": e.source,
                    "reference": e.reference,
                    "description": e.description,
                    "account": l.account,
                    "account_name": self.chart[l.account].name,
                    "account_type": self.chart[l.account].type.value,
                    "department": l.department,
                    "location": l.location,
                    "debit": float(l.debit),
                    "credit": float(l.credit),
                })
        cols = ["business_unit", "entry_id", "line_no", "date", "period", "source", "reference",
                "description", "account", "account_name", "account_type",
                "department", "location", "debit", "credit"]
        return pd.DataFrame(rows, columns=cols)

    def balance(self, account: str, as_of: date | None = None) -> Decimal:
        """Balance shown on the account's normal side (so it is usually positive)."""
        total = Decimal("0.00")
        for e in self.entries:
            if as_of and e.entry_date > as_of:
                continue
            for l in e.lines:
                if l.account == account:
                    total += l.amount
        if self.chart[account].normal_balance == "credit":
            total = -total
        return money(total)

    def trial_balance(self, as_of: date | None = None, exclude_sources=()) -> pd.DataFrame:
        """Every account with its total debit or credit balance.
        If the books are right, the two columns add up to the same number.
        Use exclude_sources=("CLOSE",) for a pre-closing trial balance."""
        net = defaultdict(lambda: Decimal("0.00"))
        for e in self.entries:
            if as_of and e.entry_date > as_of:
                continue
            if e.source in exclude_sources:
                continue
            for l in e.lines:
                net[l.account] += l.amount
        rows = []
        for num in sorted(net):
            amt = net[num]
            if amt == 0:
                continue
            rows.append({
                "account": num,
                "name": self.chart[num].name,
                "type": self.chart[num].type.value,
                "debit": float(amt) if amt > 0 else 0.0,
                "credit": float(-amt) if amt < 0 else 0.0,
            })
        return pd.DataFrame(rows, columns=["account", "name", "type", "debit", "credit"])

    # ---------- closing ----------
    def close_period(self, period: str, retained_earnings="3100") -> JournalEntry | None:
        """Move the period's revenue and expense balances into retained
        earnings, then lock the period so nobody can post into it."""
        year, month = map(int, period.split("-"))
        lines = [l for e in self.entries if self.period_of(e.entry_date) == period
                 for l in e.lines]
        net = defaultdict(lambda: Decimal("0.00"))
        for l in lines:
            if self.chart[l.account].type in (AccountType.REVENUE, AccountType.EXPENSE):
                net[l.account] += l.amount

        last_day = (pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)).date()
        closing = JournalEntry(last_day, f"Close period {period}", source="CLOSE")
        profit = Decimal("0.00")
        for acct, amt in sorted(net.items()):
            if amt > 0:      # expense with a debit balance -> credit it to zero
                closing.credit(acct, amt)
            elif amt < 0:    # revenue with a credit balance -> debit it to zero
                closing.debit(acct, -amt)
            profit -= amt
        if profit > 0:
            closing.credit(retained_earnings, profit)
        elif profit < 0:
            closing.debit(retained_earnings, -profit)

        entry = self.post(closing) if len(closing.lines) >= 2 else None
        self.closed_periods.add(period)
        return entry

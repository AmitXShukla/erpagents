"""Tools for questions about the general ledger: budget against actual,
the lines behind an account, one journal entry, and a simple income statement."""

from __future__ import annotations

from datetime import date

import pandas as pd

from erp_gl import AccountType

from .company import PinecrestERP
from .tools import Tool, ToolBox, tool


def _period_bounds(period: str) -> tuple[date, date]:
    start = pd.Period(period, freq="M")
    return start.start_time.date(), start.end_time.date()


def _actual(erp: PinecrestERP, start: date, end: date) -> pd.DataFrame:
    """Net amount per account between two dates, on each account's normal side."""
    lines = erp.gl.lines_frame()
    lines = lines[(lines.date >= pd.Timestamp(start)) & (lines.date <= pd.Timestamp(end))
                  & (lines.source != "CLOSE")]
    net = lines.groupby(["account", "account_name", "account_type"]).agg(debit=("debit", "sum"),
                                                                         credit=("credit", "sum")).reset_index()
    normal_debit = net.account_type.isin([AccountType.ASSET.value, AccountType.EXPENSE.value])
    net["actual"] = (net.debit - net.credit).where(normal_debit, net.credit - net.debit).round(2)
    return net


def ledger_tools(erp: PinecrestERP) -> list[Tool]:

    @tool(keywords=("budget", "variance", "over", "under", "plan", "actual"))
    def budget_vs_actual(period: str) -> pd.DataFrame:
        """Budget against actual for every income statement account in one month, with the variance in dollars and percent. Positive variance on an expense means we spent more than planned.

        Args:
            period: The month, like 2026-01.
        """
        start, end = _period_bounds(period)
        act = _actual(erp, start, end)
        act = act[act.account_type.isin(["revenue", "expense"])]
        bud = erp.budget[erp.budget.period == period][["account", "amount"]].rename(columns={"amount": "budget"})
        df = act.merge(bud, on="account", how="outer")
        names = {a.number: (a.name, a.type.value) for a in erp.gl.chart.values()}
        df["account_name"] = df.account.map(lambda a: names[a][0])
        df["account_type"] = df.account.map(lambda a: names[a][1])
        df = df.fillna({"actual": 0.0, "budget": 0.0})
        df["variance"] = (df.actual - df.budget).round(2)
        df["variance_pct"] = (df.variance / df.budget.where(df.budget != 0)).mul(100).round(1)
        cols = ["account", "account_name", "account_type", "budget", "actual", "variance", "variance_pct"]
        return df[cols].sort_values("account").reset_index(drop=True)

    @tool(keywords=("activity", "lines", "entries", "detail", "behind", "drill", "why"))
    def account_activity(account: str, start: date, end: date) -> pd.DataFrame:
        """The journal lines posted to one account between two dates, largest first, with source module and reference.

        Args:
            account: The four-digit account number, like 6620.
            start: First date, like 2026-01-01.
            end: Last date, like 2026-01-31.
        """
        if account not in erp.gl.chart:
            raise ValueError(f"Account {account} is not in the chart of accounts.")
        lines = erp.gl.lines_frame()
        lines = lines[(lines.account == account) & (lines.date >= pd.Timestamp(start))
                      & (lines.date <= pd.Timestamp(end)) & (lines.source != "CLOSE")].copy()
        lines["amount"] = (lines.debit - lines.credit).round(2)
        lines = lines.reindex(lines.amount.abs().sort_values(ascending=False).index)
        return lines[["entry_id", "date", "source", "reference", "description", "department", "amount"]]

    @tool(keywords=("journal", "entry", "posting"))
    def journal_entry(entry_id: int) -> dict:
        """One journal entry with all its lines.

        Args:
            entry_id: The entry number, like 7952.
        """
        for e in erp.gl.entries:
            if e.entry_id == entry_id:
                return {"entry_id": e.entry_id, "date": e.entry_date, "description": e.description,
                        "source": e.source, "reference": e.reference,
                        "lines": [{"account": l.account, "debit": l.debit, "credit": l.credit,
                                   "department": l.department} for l in e.lines]}
        raise ValueError(f"No journal entry {entry_id}.")

    @tool(keywords=("income", "statement", "profit", "loss", "net"))
    def income_statement(start: date, end: date) -> dict:
        """Revenue, expenses and net income between two dates, by account.

        Args:
            start: First date, like 2026-01-01.
            end: Last date, like 2026-01-31.
        """
        act = _actual(erp, start, end)
        rev = act[act.account_type == "revenue"]
        exp_ = act[act.account_type == "expense"]
        return {"start": start, "end": end, "revenue": round(rev.actual.sum(), 2),
                "expenses": round(exp_.actual.sum(), 2),
                "net_income": round(rev.actual.sum() - exp_.actual.sum(), 2),
                "lines": act[act.account_type.isin(["revenue", "expense"])][
                    ["account", "account_name", "actual"]].to_dict(orient="records")}

    return [budget_vs_actual, account_activity, journal_entry, income_statement]


def ledger_toolbox(erp: PinecrestERP) -> ToolBox:
    return ToolBox(ledger_tools(erp))

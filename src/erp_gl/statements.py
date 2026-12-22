"""Financial statements built from the general ledger.

- Income statement: revenue minus expenses for a period of time.
- Balance sheet: what the company owns and owes on one day.
- Cash flow statement: why cash went up or down (indirect method).
- Budget vs actual: how the real numbers compare with the plan.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from .ledger import Ledger

# Which accounts go on which line. Real ERPs keep this mapping in a
# "statement line" or "financial statement version" table.
COGS = ["5000"]
OPERATING_EXPENSES = ["6000", "6100", "6200", "6300", "6400", "6600"]
INTEREST = ["6500"]
CASH = ["1000", "1010"]
CURRENT_ASSETS = ["1000", "1010", "1100", "1200", "1210", "1300"]
FIXED_ASSETS = ["1500", "1510"]
CURRENT_LIABILITIES = ["2000", "2100", "2200"]
LONG_TERM_LIABILITIES = ["2500"]


def _net(lines: pd.DataFrame, accounts) -> float:
    """Debit minus credit for a group of accounts."""
    sel = lines[lines.account.isin(accounts)]
    return round(float((sel.debit - sel.credit).sum()), 2) + 0.0   # + 0.0 turns -0.0 into 0.0


def _period_lines(gl: Ledger, start: date | None, end: date, exclude_close=True) -> pd.DataFrame:
    lines = gl.lines_frame()
    if exclude_close:
        lines = lines[lines.source != "CLOSE"]
    mask = lines.date <= pd.Timestamp(end)
    if start is not None:
        mask &= lines.date >= pd.Timestamp(start)
    return lines[mask]


def income_statement(gl: Ledger, start: date, end: date) -> pd.Series:
    lines = _period_lines(gl, start, end)
    revenue_accts = [a for a, acc in gl.chart.items() if acc.type.value == "revenue"]
    revenue = -_net(lines, revenue_accts)
    cogs = _net(lines, COGS)
    opex = _net(lines, OPERATING_EXPENSES)
    interest = _net(lines, INTEREST)
    gross = revenue - cogs
    operating = gross - opex
    return pd.Series({
        "Revenue": revenue,
        "Cost of goods sold": cogs,
        "Gross profit": round(gross, 2),
        "Operating expenses": opex,
        "Operating income": round(operating, 2),
        "Interest and bank fees": interest,
        "Net income": round(operating - interest, 2),
    })


def balance_sheet(gl: Ledger, as_of: date) -> pd.Series:
    # Closing entries only move profit into retained earnings, so the
    # balance sheet is the same with or without them. We keep them out and
    # show this year's profit on its own line, as most reports do.
    lines = _period_lines(gl, None, as_of)
    pl_accts = [a for a, acc in gl.chart.items() if acc.type.value in ("revenue", "expense")]
    current_assets = _net(lines, CURRENT_ASSETS)
    fixed_assets = _net(lines, FIXED_ASSETS)
    current_liab = -_net(lines, CURRENT_LIABILITIES)
    long_liab = -_net(lines, LONG_TERM_LIABILITIES)
    capital = -_net(lines, ["3000"])
    retained = -_net(lines, ["3100"])
    current_profit = -_net(lines, pl_accts)
    total_assets = round(current_assets + fixed_assets, 2)
    total_liab = round(current_liab + long_liab, 2)
    total_equity = round(capital + retained + current_profit, 2)
    return pd.Series({
        "Current assets": current_assets,
        "Fixed assets (net)": fixed_assets,
        "Total assets": total_assets,
        "Current liabilities": current_liab,
        "Long-term liabilities": long_liab,
        "Total liabilities": total_liab,
        "Owner capital": capital,
        "Retained earnings": retained,
        "Profit this year": round(current_profit, 2),
        "Total equity": total_equity,
        "Liabilities + equity": round(total_liab + total_equity, 2),
    })


def cash_flow(gl: Ledger, start: date, end: date) -> pd.Series:
    """Indirect method: start from net income and explain the change in cash."""
    lines = _period_lines(gl, start, end)
    ni = income_statement(gl, start, end)["Net income"]
    depreciation = _net(lines, ["6400"])
    # An increase in an asset uses cash; an increase in a liability gives cash.
    d_receivables = -_net(lines, ["1100"])
    d_inventory = -_net(lines, ["1200", "1210", "1300"])
    d_payables = -_net(lines, CURRENT_LIABILITIES)
    operating = ni + depreciation + d_receivables + d_inventory + d_payables
    investing = -_net(lines, ["1500"])
    financing = -_net(lines, ["2500", "3000", "3100"])
    change = round(operating + investing + financing, 2)
    return pd.Series({
        "Net income": ni,
        "Add back depreciation": depreciation,
        "Change in receivables": d_receivables,
        "Change in inventory and prepaids": d_inventory,
        "Change in payables and taxes owed": d_payables,
        "Cash from operations": round(operating, 2),
        "Cash from investing": investing,
        "Cash from financing": financing,
        "Net change in cash": change,
        "Check: change in cash accounts": _net(lines, CASH),
    })


def budget_vs_actual(gl: Ledger, budget: pd.DataFrame) -> pd.DataFrame:
    """budget has columns period, account, amount (positive numbers on the
    account's normal side). Returns actual, budget, variance and variance %."""
    lines = gl.lines_frame()
    lines = lines[lines.source != "CLOSE"]
    lines = lines.assign(net=lines.debit - lines.credit)
    actual = lines.groupby(["period", "account"]).net.sum().reset_index()
    sign = actual.account.map(lambda a: 1 if gl.chart[a].normal_balance == "debit" else -1)
    actual["actual"] = (actual.net * sign).round(2)
    out = budget.merge(actual[["period", "account", "actual"]], on=["period", "account"], how="left")
    out["actual"] = out.actual.fillna(0.0)
    out["variance"] = (out.actual - out.amount).round(2)
    out["variance_pct"] = (out.variance / out.amount * 100).round(1)
    return out.rename(columns={"amount": "budget"})

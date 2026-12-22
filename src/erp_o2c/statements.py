"""Financial statements for any chart of accounts.

Book 1's erp_gl.statements maps fixed account numbers of Riverbend
Coffee to statement lines. Here we group by account *type* and by the
first digits of the account number, so the same code works for Pinecrest
Outfitters or any other chart that follows the usual numbering:
1xxx assets, 2xxx liabilities, 3xxx equity, 4xxx revenue, 5xxx-6xxx expenses.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from erp_gl import Ledger


def _lines(gl: Ledger, start: date | None, end: date) -> pd.DataFrame:
    lines = gl.lines_frame()
    lines = lines[lines.source != "CLOSE"]
    mask = lines.date <= pd.Timestamp(end)
    if start is not None:
        mask &= lines.date >= pd.Timestamp(start)
    out = lines[mask].copy()
    out["net"] = out.debit - out.credit
    return out


def account_balances(gl: Ledger, as_of: date, start: date | None = None) -> pd.DataFrame:
    """Balance of every account on its normal side (usually positive)."""
    lines = _lines(gl, start, as_of)
    bal = lines.groupby("account").net.sum()
    rows = []
    for num, net in bal.items():
        acc = gl.chart[num]
        amount = net if acc.normal_balance == "debit" else -net
        rows.append({"account": num, "name": acc.name, "type": acc.type.value,
                     "balance": round(float(amount), 2) + 0.0})
    return pd.DataFrame(rows, columns=["account", "name", "type", "balance"])


def income_statement(gl: Ledger, start: date, end: date) -> pd.DataFrame:
    """Revenue, each expense account, and the result for the period."""
    bal = account_balances(gl, end, start)
    rev = bal[bal.type == "revenue"]
    exp = bal[bal.type == "expense"]
    rows = [("Revenue", r.name, r.balance) for r in rev.itertuples()]
    rows.append(("Revenue", "Total revenue", round(rev.balance.sum(), 2)))
    rows += [("Expenses", r.name, r.balance) for r in exp.itertuples()]
    rows.append(("Expenses", "Total expenses", round(exp.balance.sum(), 2)))
    rows.append(("Result", "Net income", round(rev.balance.sum() - exp.balance.sum(), 2)))
    return pd.DataFrame(rows, columns=["section", "line", "amount"])


def balance_sheet(gl: Ledger, as_of: date) -> pd.DataFrame:
    """Assets = liabilities + equity, with this year's result on its own line."""
    bal = account_balances(gl, as_of)
    assets = bal[bal.type == "asset"]
    liab = bal[bal.type == "liability"]
    equity = bal[bal.type == "equity"]
    profit = (bal[bal.type == "revenue"].balance.sum() - bal[bal.type == "expense"].balance.sum())
    rows = [("Assets", r.name, r.balance) for r in assets.itertuples()]
    rows.append(("Assets", "Total assets", round(assets.balance.sum(), 2)))
    rows += [("Liabilities", r.name, r.balance) for r in liab.itertuples()]
    rows.append(("Liabilities", "Total liabilities", round(liab.balance.sum(), 2)))
    rows += [("Equity", r.name, r.balance) for r in equity.itertuples()]
    rows.append(("Equity", "Result not yet closed", round(profit, 2)))
    total_eq = equity.balance.sum() + profit
    rows.append(("Equity", "Total equity", round(total_eq, 2)))
    rows.append(("Check", "Liabilities + equity", round(liab.balance.sum() + total_eq, 2)))
    return pd.DataFrame(rows, columns=["section", "line", "amount"])

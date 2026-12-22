"""The accounts that procure to pay posts to.

Book 1 built the chart of accounts. Procure to pay needs a few more
accounts, so we add them to the same chart. We never build a second
ledger: every purchase lands in the general ledger from book 1.
"""

from __future__ import annotations

from dataclasses import dataclass

from erp_gl import Account, AccountType


@dataclass(frozen=True)
class PostingRules:
    """Which account each procure to pay event uses.

    Keeping the numbers in one place means a company can change its
    chart of accounts without touching the posting code.
    """
    inventory: str = "1220"          # stocked items wait here until they are used
    gr_ir: str = "2010"              # goods received, invoice not yet received
    accounts_payable: str = "2000"   # we owe the supplier
    cash: str = "1000"               # the bank account we pay from
    price_variance: str = "6710"     # invoice price differs from the PO price
    discounts_taken: str = "6720"    # early payment discounts (a credit to expense)
    freight: str = "6730"            # delivery charges on supplier invoices
    sales_tax: str = "6740"          # sales tax we pay to suppliers (use tax)
    supplies_expense: str = "6750"   # stocked items issued to a department


P2P_ACCOUNTS = [
    ("1220", "Inventory - Supplies", AccountType.ASSET),
    ("2010", "GR/IR Clearing", AccountType.LIABILITY),
    ("6710", "Purchase Price Variance", AccountType.EXPENSE),
    ("6720", "Purchase Discounts Taken", AccountType.EXPENSE),
    ("6730", "Freight In", AccountType.EXPENSE),
    ("6740", "Sales and Use Tax on Purchases", AccountType.EXPENSE),
    ("6750", "Supplies Expense", AccountType.EXPENSE),
]


def extend_chart(chart: dict[str, Account], extra=P2P_ACCOUNTS) -> dict[str, Account]:
    """Return a copy of the chart with the procure to pay accounts added.

    If an account number already exists we keep the existing one, so
    running this twice is safe.
    """
    new_chart = dict(chart)
    for number, name, typ in extra:
        new_chart.setdefault(number, Account(number, name, typ))
    return new_chart

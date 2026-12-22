"""Chart of accounts for our sample company.

Every amount in a ledger lands on an account. An account has a number,
a name and a type. The type tells us which side (debit or credit)
makes the balance go up.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AccountType(str, Enum):
    ASSET = "asset"
    LIABILITY = "liability"
    EQUITY = "equity"
    REVENUE = "revenue"
    EXPENSE = "expense"


# Which side increases the balance of each account type.
NORMAL_BALANCE = {
    AccountType.ASSET: "debit",
    AccountType.EXPENSE: "debit",
    AccountType.LIABILITY: "credit",
    AccountType.EQUITY: "credit",
    AccountType.REVENUE: "credit",
}


@dataclass(frozen=True)
class Account:
    number: str
    name: str
    type: AccountType
    active: bool = True

    @property
    def normal_balance(self) -> str:
        return NORMAL_BALANCE[self.type]


def default_chart_of_accounts() -> dict[str, Account]:
    """The chart of accounts used by Riverbend Coffee Roasters,
    the sample company that runs through this book.

    The numbering follows a common pattern:
    1xxx assets, 2xxx liabilities, 3xxx equity,
    4xxx revenue, 5xxx-6xxx expenses.
    """
    rows = [
        ("1000", "Cash - Operating Bank", AccountType.ASSET),
        ("1010", "Cash - Payroll Bank", AccountType.ASSET),
        ("1100", "Accounts Receivable", AccountType.ASSET),
        ("1200", "Inventory - Green Coffee", AccountType.ASSET),
        ("1210", "Inventory - Roasted Coffee", AccountType.ASSET),
        ("1300", "Prepaid Expenses", AccountType.ASSET),
        ("1500", "Roasting Equipment", AccountType.ASSET),
        ("1510", "Accumulated Depreciation", AccountType.ASSET),
        ("2000", "Accounts Payable", AccountType.LIABILITY),
        ("2100", "Accrued Payroll", AccountType.LIABILITY),
        ("2200", "Sales Tax Payable", AccountType.LIABILITY),
        ("2500", "Bank Loan", AccountType.LIABILITY),
        ("3000", "Owner Capital", AccountType.EQUITY),
        ("3100", "Retained Earnings", AccountType.EQUITY),
        ("4000", "Cafe Sales", AccountType.REVENUE),
        ("4100", "Wholesale Sales", AccountType.REVENUE),
        ("4200", "Online Sales", AccountType.REVENUE),
        ("5000", "Cost of Goods Sold", AccountType.EXPENSE),
        ("6000", "Salaries and Wages", AccountType.EXPENSE),
        ("6100", "Rent", AccountType.EXPENSE),
        ("6200", "Utilities", AccountType.EXPENSE),
        ("6300", "Marketing", AccountType.EXPENSE),
        ("6400", "Depreciation Expense", AccountType.EXPENSE),
        ("6500", "Bank Fees and Interest", AccountType.EXPENSE),
        ("6600", "Office and Software", AccountType.EXPENSE),
    ]
    return {num: Account(num, name, typ) for num, name, typ in rows}

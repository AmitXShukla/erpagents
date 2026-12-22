"""The accounts that order to cash posts to.

Book 1 built the chart of accounts. Selling to customers needs a few
more accounts, so we add them to the same chart. We never build a
second ledger: every sale lands in the general ledger from book 1.
"""

from __future__ import annotations

from dataclasses import dataclass

from erp_gl import Account, AccountType


@dataclass(frozen=True)
class PostingRules:
    """Which account each order to cash event uses.

    Keeping the numbers in one place means a company can change its
    chart of accounts without touching the posting code.
    """
    cash: str = "1000"               # the bank account money lands in
    card_clearing: str = "1050"      # card money captured, not yet paid out by the processor
    receivables: str = "1100"        # customers owe us
    allowance: str = "1190"          # allowance for doubtful accounts (a minus asset)
    inventory: str = "1300"          # goods in our fulfillment centers
    gr_ir: str = "2010"              # goods received from a supplier, invoice not yet in
    sales_tax: str = "2200"          # tax we collect for the state and must pay over
    customer_deposits: str = "2300"  # paid by the customer, not yet shipped
    gift_cards: str = "2310"         # gift cards sold and not yet used
    refund_liability: str = "2320"   # refunds we expect to give for returns
    web_sales: str = "4000"          # product sales on the online store
    wholesale_sales: str = "4010"    # product sales to shops on credit
    shipping_income: str = "4100"    # what customers pay us for delivery
    breakage: str = "4200"           # gift card balances we expect never to be used
    returns: str = "4900"            # sales returns and allowances (reduces revenue)
    discounts: str = "4910"          # early payment discounts given to wholesale customers
    cogs: str = "5000"               # cost of the goods we shipped
    shrinkage: str = "5010"          # lost, damaged or written-down stock
    card_fees: str = "6510"          # what the card processor keeps
    shipping_expense: str = "6620"   # what the carrier charges us
    bad_debt: str = "6640"           # customer balances we will never collect
    chargebacks: str = "6650"        # card payments taken back after fraud claims


O2C_ACCOUNTS = [
    ("1050", "Card Payments Clearing", AccountType.ASSET),
    ("1100", "Accounts Receivable - Trade", AccountType.ASSET),
    ("1190", "Allowance for Doubtful Accounts", AccountType.ASSET),
    ("1300", "Inventory - Merchandise", AccountType.ASSET),
    ("2010", "GR/IR Clearing", AccountType.LIABILITY),
    ("2200", "Sales Tax Payable", AccountType.LIABILITY),
    ("2300", "Customer Deposits", AccountType.LIABILITY),
    ("2310", "Gift Card Liability", AccountType.LIABILITY),
    ("2320", "Refund Liability", AccountType.LIABILITY),
    ("4000", "Product Sales - Web", AccountType.REVENUE),
    ("4010", "Product Sales - Wholesale", AccountType.REVENUE),
    ("4100", "Shipping Income", AccountType.REVENUE),
    ("4200", "Gift Card Breakage", AccountType.REVENUE),
    ("4900", "Sales Returns and Allowances", AccountType.REVENUE),
    ("4910", "Sales Discounts", AccountType.REVENUE),
    ("5000", "Cost of Goods Sold", AccountType.EXPENSE),
    ("5010", "Inventory Shrinkage", AccountType.EXPENSE),
    ("6510", "Card Processing Fees", AccountType.EXPENSE),
    ("6620", "Outbound Shipping", AccountType.EXPENSE),
    ("6640", "Bad Debt Expense", AccountType.EXPENSE),
    ("6650", "Chargeback Losses", AccountType.EXPENSE),
]


def extend_chart(chart: dict[str, Account], extra=O2C_ACCOUNTS) -> dict[str, Account]:
    """Return a copy of the chart with the order to cash accounts added.

    If an account number already exists we keep the existing one, so
    running this twice is safe.
    """
    new_chart = dict(chart)
    for number, name, typ in extra:
        new_chart.setdefault(number, Account(number, name, typ))
    return new_chart

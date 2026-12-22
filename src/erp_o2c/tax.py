"""Sales tax, kept simple.

In the United States, sales tax is set by each state, and cities and
counties add their own rates on top. An online store usually charges
the tax of the place it ships to. Real stores buy a tax service that
knows thousands of local rates. In this book we use one simplified rate
per state: the statewide base rate only, with no local add-ons. That is
enough to learn how tax flows through an order and into the ledger.

A few states do not tax most clothing (and shoes). New York does not tax
clothing items under $110. Customers who buy to resell (our wholesale
shops) give us a resale certificate and pay no sales tax at all.
"""

from __future__ import annotations

from decimal import Decimal

from erp_gl import money

# Simplified statewide base rates (percent). No local taxes. These are
# sample data for learning, not tax advice; check current rates before
# using them for anything real.
STATE_RATE = {
    "AK": 0.0, "AZ": 5.6, "CA": 7.25, "CO": 2.9, "CT": 6.35, "FL": 6.0, "GA": 4.0,
    "ID": 6.0, "IL": 6.25, "MA": 6.25, "MD": 6.0, "ME": 5.5, "MI": 6.0, "MN": 6.875,
    "MT": 0.0, "NC": 4.75, "NH": 0.0, "NJ": 6.625, "NM": 4.875, "NV": 6.85, "NY": 4.0,
    "OH": 5.75, "OR": 0.0, "PA": 6.0, "TN": 7.0, "TX": 6.25, "UT": 4.85, "VA": 4.3,
    "VT": 6.0, "WA": 6.5, "WI": 5.0, "WY": 4.0, "DE": 0.0,
}

CLOTHING_EXEMPT = {"MN", "NJ", "PA", "VT"}
NY_CLOTHING_LIMIT = Decimal("110")


def tax_rate(state: str, tax_code: str = "general", unit_price: Decimal | None = None,
             exempt: bool = False) -> Decimal:
    """The tax rate (as a fraction, like 0.0725) for one line."""
    if exempt:
        return Decimal("0")
    if tax_code == "clothing":
        if state in CLOTHING_EXEMPT:
            return Decimal("0")
        if state == "NY" and unit_price is not None and Decimal(str(unit_price)) < NY_CLOTHING_LIMIT:
            return Decimal("0")
    return Decimal(str(STATE_RATE.get(state, 0.0))) / 100


def line_tax(amount, state: str, tax_code: str = "general", unit_price=None,
             exempt: bool = False) -> Decimal:
    return money(Decimal(str(amount)) * tax_rate(state, tax_code, unit_price, exempt))

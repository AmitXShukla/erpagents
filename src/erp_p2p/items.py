"""Items and the UNSPSC code.

An item is anything we buy: a box of gloves, a case of toilet paper,
a ventilator. Every item has one row in the item master.

UNSPSC (United Nations Standard Products and Services Code) gives each
kind of product an 8-digit code with four levels:

    42 13 22 03
    |  |  |  +-- commodity  (the product itself)
    |  |  +----- class
    |  +-------- family
    +----------- segment    (the broadest group)
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from erp_gl import money


def unspsc_levels(code: str | int) -> dict[str, str]:
    """Split an 8-digit UNSPSC code into its four levels.

    Each level keeps the digits of the levels above it and pads the
    rest with zeros, the way the official code list writes them.
    """
    code = str(code).strip()
    if len(code) != 8 or not code.isdigit():
        raise ValueError(f"A UNSPSC code has 8 digits, got {code!r}")
    return {
        "segment": code[:2] + "000000",
        "family": code[:4] + "0000",
        "class": code[:6] + "00",
        "commodity": code,
    }


def gtin_check_digit(body: str) -> int:
    """The last digit of a GTIN (the barcode number) is a check digit.

    Starting from the right, multiply the digits by 3, 1, 3, 1 ...,
    add them up, and take the number that brings the sum up to the
    next multiple of 10.
    """
    total = 0
    for i, ch in enumerate(reversed(body)):
        total += int(ch) * (3 if i % 2 == 0 else 1)
    return (10 - total % 10) % 10


def is_valid_gtin(gtin: str) -> bool:
    gtin = str(gtin).strip()
    if len(gtin) not in (8, 12, 13, 14) or not gtin.isdigit():
        return False
    return gtin_check_digit(gtin[:-1]) == int(gtin[-1])


@dataclass(frozen=True)
class Item:
    item_id: str                 # our own item number, like "ITM-10001"
    description: str
    unspsc: str                  # 8-digit UNSPSC commodity code
    uom: str = "EA"              # unit of measure: EA (each), BX (box), CS (case)
    standard_cost: Decimal = Decimal("0.00")
    gtin: str = ""               # barcode number from the manufacturer
    category: str = ""           # our own short group name, like "Cleaning Supplies"
    essential: bool = False      # needed every day to keep patients and staff safe
    critical: bool = False       # running out stops care (ventilators, oxygen)
    stocked: bool = True         # kept in a storeroom (True) or bought when needed (False)
    account: str = ""            # optional: always charge this account (like 1500 for equipment)
    expense_account: str = ""    # optional: expense account when the item is issued from stock
    active: bool = True

    def __post_init__(self):
        object.__setattr__(self, "standard_cost", money(self.standard_cost))
        unspsc_levels(self.unspsc)   # raises if the code is not 8 digits

    @property
    def segment(self) -> str:
        return unspsc_levels(self.unspsc)["segment"]

    @property
    def family(self) -> str:
        return unspsc_levels(self.unspsc)["family"]

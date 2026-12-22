"""The product catalog: what we sell, and at what price.

A **SKU** (stock keeping unit) is one thing you can put in a box and
ship: "Cascade rain jacket, size M". Several SKUs that differ only by
size or colour share one **style** ("Cascade rain jacket"). Shoppers
see the style on the web page and pick a size; the warehouse only ever
sees SKUs.

Every SKU also has a GTIN, the number under the barcode. The last digit
of a GTIN is a check digit, so a scanner can tell when a digit was
misread.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from erp_gl import money


def gtin_check_digit(body: str) -> int:
    """The last digit of a GTIN is a check digit.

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
class Product:
    sku: str                     # like "RJK-4001-M"
    name: str                    # like "Cascade rain jacket, M"
    category: str                # like "Rain Gear"
    unit_cost: Decimal           # what one unit costs us (standard cost)
    list_price: Decimal          # the price on the online store
    style_id: str = ""           # SKUs of one style share it, like "RJK-4001"
    size: str = ""
    weight_lb: Decimal = Decimal("1")
    gtin: str = ""
    tax_code: str = "general"    # "general" or "clothing" (some states do not tax clothing)
    season: str = "all"          # "summer", "winter", "rain" or "all": when it sells best
    status: str = "active"       # active, discontinued

    def __post_init__(self):
        object.__setattr__(self, "unit_cost", money(self.unit_cost))
        object.__setattr__(self, "list_price", money(self.list_price))
        object.__setattr__(self, "weight_lb", Decimal(str(self.weight_lb)))
        if not self.style_id:
            object.__setattr__(self, "style_id", self.sku)
        if self.list_price < self.unit_cost:
            raise ValueError(f"{self.sku}: list price is below cost.")
        if self.gtin and not is_valid_gtin(self.gtin):
            raise ValueError(f"{self.sku}: GTIN {self.gtin} has a wrong check digit.")

    @property
    def margin(self) -> Decimal:
        """Gross margin per unit at list price, in dollars."""
        return self.list_price - self.unit_cost

    @property
    def margin_pct(self) -> Decimal:
        """Gross margin as a share of the price: (price - cost) / price."""
        return (self.margin / self.list_price).quantize(Decimal("0.0001"))


@dataclass(frozen=True)
class PriceList:
    """A named set of prices. 'WEB' is the list price; 'WHOLESALE' is a
    share of it. Real ERPs keep one row per SKU per price list; a
    percentage of list is the most common simple rule."""
    name: str
    pct_of_list: Decimal = Decimal("1")

    def price(self, product: Product) -> Decimal:
        return money(product.list_price * Decimal(str(self.pct_of_list)))


WEB = PriceList("WEB", Decimal("1"))
WHOLESALE = PriceList("WHOLESALE", Decimal("0.55"))


@dataclass(frozen=True)
class Promotion:
    """A promo code: a percentage off for a date range, for some categories
    (or all), on orders above a minimum amount."""
    code: str
    pct_off: Decimal
    start: date
    end: date
    categories: tuple[str, ...] = ()     # empty = every category
    min_order: Decimal = Decimal("0")
    channel: str = "web"

    def applies(self, product: Product, on: date) -> bool:
        if not (self.start <= on <= self.end):
            return False
        return not self.categories or product.category in self.categories

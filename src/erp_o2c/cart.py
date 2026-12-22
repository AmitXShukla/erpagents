"""The shopping cart.

A cart is not an order. It lives in the web shop, it can change every
second, and most carts are never bought (they are "abandoned"). Only at
checkout does a cart become a sales order in the ERP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Cart:
    cart_id: str                         # like "CART-0001"
    created: datetime
    customer_id: str = ""                # empty for a guest who has not signed in
    items: dict[str, int] = field(default_factory=dict)   # sku -> quantity
    promo_code: str = ""
    ship_to_state: str = ""
    status: str = "open"                 # open -> checked_out / abandoned
    order_id: str = ""                   # set at checkout
    events: list[tuple[datetime, str, str, int]] = field(default_factory=list)

    def add(self, sku: str, qty: int = 1, at: datetime | None = None) -> "Cart":
        if self.status != "open":
            raise ValueError(f"Cart {self.cart_id} is {self.status}.")
        if qty <= 0:
            raise ValueError("Add a quantity above zero.")
        self.items[sku] = self.items.get(sku, 0) + qty
        self.events.append((at or self.created, "add", sku, qty))
        return self

    def remove(self, sku: str, qty: int | None = None, at: datetime | None = None) -> "Cart":
        if sku not in self.items:
            return self
        take = self.items[sku] if qty is None else min(qty, self.items[sku])
        self.items[sku] -= take
        if self.items[sku] == 0:
            del self.items[sku]
        self.events.append((at or self.created, "remove", sku, take))
        return self

    @property
    def units(self) -> int:
        return sum(self.items.values())

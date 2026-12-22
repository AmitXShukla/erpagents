"""Where customers are, which fulfillment center serves them, and a simple
carrier rate card.

Real carriers price by "zone": how far the box travels, from zone 2
(close) to zone 8 (across the country), and by weight. The table here
is a simplified sample rate card for learning, not a real carrier's prices.
"""

from __future__ import annotations

from decimal import Decimal

from erp_gl import money

REGION = {
    "WA": "West", "OR": "West", "CA": "West", "NV": "West", "AZ": "West", "AK": "West",
    "CO": "Mountain", "UT": "Mountain", "ID": "Mountain", "MT": "Mountain", "WY": "Mountain", "NM": "Mountain",
    "TX": "South", "FL": "South", "GA": "South", "NC": "South", "TN": "South", "VA": "South",
    "IL": "Midwest", "MI": "Midwest", "MN": "Midwest", "OH": "Midwest", "WI": "Midwest",
    "NY": "Northeast", "PA": "Northeast", "MA": "Northeast", "NJ": "Northeast", "VT": "Northeast",
    "NH": "Northeast", "ME": "Northeast", "CT": "Northeast", "MD": "Northeast", "DE": "Northeast",
}

# Orders to these states ship from Reno; everything else ships from Denver.
WEST = {"CA", "OR", "WA", "NV", "AZ", "ID", "AK"}

LOCATION_STATE = {"DEN": "CO", "RNO": "NV"}

# Rough west-to-east order of the regions, used to estimate distance.
_ORDER = {"West": 0, "Mountain": 1, "South": 2, "Midwest": 2, "Northeast": 3}


def home_location(state: str) -> str:
    """The fulfillment center that normally serves a state."""
    return "RNO" if state in WEST else "DEN"


def zone(from_location: str, to_state: str) -> int:
    """Carrier zone 2 (near) to 8 (far), simplified."""
    origin = LOCATION_STATE.get(from_location, "CO")
    if origin == to_state:
        return 2
    a, b = REGION.get(origin, "Mountain"), REGION.get(to_state, "Midwest")
    if a == b:
        return 3
    return min(4 + 2 * abs(_ORDER[a] - _ORDER[b]) - 1, 8)


def carrier_rate(weight_lb, from_location: str, to_state: str) -> Decimal:
    """Sample ground rate: a base by zone plus a price per pound by zone."""
    z = zone(from_location, to_state)
    w = max(Decimal(str(weight_lb)), Decimal("1"))
    return money(Decimal("6.50") + Decimal("0.90") * z + w * (Decimal("0.45") + Decimal("0.08") * z))

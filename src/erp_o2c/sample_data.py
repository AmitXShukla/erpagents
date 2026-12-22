"""Sample data for Pinecrest Outfitters.

IMPORTANT: everything in this file is made up. Pinecrest Outfitters is
not a real company, and its customers and wholesale shops are not real.
We build the numbers with numpy so they *look* like the sales data of a
real online outdoor store: more orders on Mondays than Saturdays, tents
in summer and down jackets in winter, rain gear in spring and fall, and
a huge spike on Black Friday and Cyber Monday. With a fixed random seed
you get the same numbers every time, so the numbers in the book match
your screen.

The GTIN barcode numbers use the 02 prefix, which GS1 keeps for numbers
used inside one company, so they never match a real product. Sales tax
rates are simplified statewide base rates (see tax.py).
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from erp_gl import Account, AccountType

from .catalog import Product, Promotion, gtin_check_digit
from .documents import Customer
from .tax import STATE_RATE, CLOTHING_EXEMPT, NY_CLOTHING_LIMIT

COMPANY = "Pinecrest Outfitters"
BUSINESS_UNIT = "PCO01"

LOCATIONS = pd.DataFrame([
    ("HQ", "Head office", "Denver", "CO", "Office"),
    ("DEN", "Denver Fulfillment Center", "Commerce City", "CO", "Warehouse"),
    ("RNO", "Reno Fulfillment Center", "Sparks", "NV", "Warehouse"),
], columns=["location", "name", "city", "state", "kind"])

DEPARTMENTS = pd.DataFrame([
    ("D100", "Online Store", "Sales"),
    ("D200", "Wholesale", "Sales"),
    ("D300", "Fulfillment", "Operations"),
    ("D400", "Customer Service", "Operations"),
    ("D500", "Marketing", "Sales"),
    ("D900", "Administration", "Support"),
], columns=["department", "name", "group"])

from .geo import REGION, WEST  # noqa: E402  (kept here so chapters can import them from sample_data)

# Share of web orders by ship-to state (roughly people, with a tilt to
# states where many people hike and camp).
STATE_WEIGHT = {
    "CA": 14, "TX": 7, "CO": 7, "WA": 6, "NY": 6, "FL": 5, "OR": 4, "PA": 3.5, "IL": 3.5,
    "UT": 3.5, "AZ": 3, "NC": 3, "MA": 2.5, "MI": 2.5, "MN": 2.5, "VA": 2.5, "GA": 2.5,
    "NJ": 2.2, "OH": 2.2, "ID": 1.8, "MT": 1.6, "TN": 1.6, "WI": 1.5, "MD": 1.5, "NV": 1.4,
    "NM": 1.0, "VT": 0.8, "NH": 0.8, "ME": 0.8, "CT": 0.8, "WY": 0.6, "AK": 0.5, "DE": 0.3,
}


def pinecrest_chart() -> dict[str, Account]:
    """The chart of accounts of Pinecrest Outfitters.

    It follows the same numbering as book 1 (1xxx assets, 2xxx
    liabilities, 3xxx equity, 4xxx revenue, 5xxx cost of sales, 6xxx
    expenses) and uses the same Account class, so the general ledger
    from book 1 works as is.
    """
    A, L, E, R, X = (AccountType.ASSET, AccountType.LIABILITY, AccountType.EQUITY,
                     AccountType.REVENUE, AccountType.EXPENSE)
    rows = [
        ("1000", "Cash - Operating Bank", A),
        ("1050", "Card Payments Clearing", A),
        ("1100", "Accounts Receivable - Trade", A),
        ("1190", "Allowance for Doubtful Accounts", A),
        ("1300", "Inventory - Merchandise", A),
        ("1400", "Prepaid Expenses", A),
        ("1500", "Warehouse Equipment", A),
        ("1510", "Accumulated Depreciation", A),
        ("2000", "Accounts Payable", L),
        ("2010", "GR/IR Clearing", L),
        ("2100", "Accrued Payroll", L),
        ("2200", "Sales Tax Payable", L),
        ("2300", "Customer Deposits", L),
        ("2310", "Gift Card Liability", L),
        ("2320", "Refund Liability", L),
        ("2500", "Bank Loan", L),
        ("3000", "Contributed Capital", E),
        ("3100", "Retained Earnings", E),
        ("4000", "Product Sales - Web", R),
        ("4010", "Product Sales - Wholesale", R),
        ("4100", "Shipping Income", R),
        ("4200", "Gift Card Breakage", R),
        ("4900", "Sales Returns and Allowances", R),
        ("4910", "Sales Discounts", R),
        ("5000", "Cost of Goods Sold", X),
        ("5010", "Inventory Shrinkage", X),
        ("6000", "Salaries and Wages", X),
        ("6100", "Rent", X),
        ("6200", "Utilities", X),
        ("6300", "Marketing and Advertising", X),
        ("6400", "Depreciation Expense", X),
        ("6500", "Bank Fees and Interest", X),
        ("6510", "Card Processing Fees", X),
        ("6600", "Office and Software", X),
        ("6620", "Outbound Shipping", X),
        ("6630", "Packaging Supplies", X),
        ("6640", "Bad Debt Expense", X),
        ("6650", "Chargeback Losses", X),
    ]
    return {num: Account(num, name, typ) for num, name, typ in rows}


# ------------------------------------------------------------------ catalog
# style_id, name, category, cost, list price, weight lb, tax code, season, sizes, popularity
_STYLES = [
    ("TNT-1001", "Ridgeline 2-person backpacking tent", "Tents", 128.00, 279.00, 4.2, "general", "summer", [""], 2.0),
    ("TNT-1002", "Basecamp 4-person family tent", "Tents", 165.00, 349.00, 11.5, "general", "summer", [""], 1.2),
    ("TNT-1003", "Trail tarp shelter", "Tents", 38.00, 89.00, 1.4, "general", "summer", [""], 1.0),
    ("SLP-2001", "Alpine 20F down sleeping bag", "Sleeping", 118.00, 259.00, 2.6, "general", "all", [""], 1.5),
    ("SLP-2002", "Summer 40F synthetic sleeping bag", "Sleeping", 34.00, 79.00, 2.9, "general", "summer", [""], 1.8),
    ("SLP-2003", "Self-inflating sleeping pad", "Sleeping", 29.00, 69.00, 2.1, "general", "summer", [""], 2.0),
    ("PCK-3001", "Summit 50L backpack", "Packs", 82.00, 189.00, 3.4, "general", "all", [""], 2.0),
    ("PCK-3002", "Daytripper 22L daypack", "Packs", 24.00, 59.00, 1.1, "general", "all", [""], 3.0),
    ("RJK-4001", "Cascade rain jacket", "Rain Gear", 42.00, 99.00, 0.9, "clothing", "rain", ["S", "M", "L", "XL"], 4.0),
    ("RJK-4002", "Packable rain poncho", "Rain Gear", 7.00, 19.00, 0.4, "clothing", "rain", [""], 2.5),
    ("RPT-4003", "Cascade rain pants", "Rain Gear", 26.00, 59.00, 0.7, "clothing", "rain", ["M", "L"], 1.6),
    ("UMB-4004", "Trekking umbrella", "Rain Gear", 9.00, 25.00, 0.6, "general", "rain", [""], 1.5),
    ("DJK-5001", "Summit 650 down jacket", "Insulation", 74.00, 189.00, 1.1, "clothing", "winter", ["S", "M", "L", "XL"], 4.0),
    ("FLC-5002", "Midweight fleece pullover", "Insulation", 21.00, 59.00, 0.9, "clothing", "winter", ["M", "L"], 2.5),
    ("HAT-5003", "Merino beanie", "Insulation", 6.00, 24.00, 0.2, "clothing", "winter", [""], 2.5),
    ("GLV-5004", "Insulated gloves", "Insulation", 11.00, 34.00, 0.4, "clothing", "winter", ["M", "L"], 1.6),
    ("BOT-6001", "Trailhead waterproof hiking boots", "Footwear", 58.00, 149.00, 2.8, "clothing", "all", ["8", "9", "10", "11"], 3.2),
    ("SOK-6002", "Merino hiking socks, 2 pack", "Footwear", 7.00, 22.00, 0.3, "clothing", "all", [""], 4.0),
    ("SNW-7001", "Aluminum snowshoes", "Snow", 52.00, 139.00, 4.0, "general", "winter", [""], 1.2),
    ("SNW-7002", "Trekking poles, pair", "Snow", 18.00, 49.00, 1.2, "general", "all", [""], 1.8),
    ("CK-8001", "Compact camp stove", "Camp Kitchen", 21.00, 54.00, 0.8, "general", "summer", [""], 1.8),
    ("CK-8002", "Fuel canister, 230 g", "Camp Kitchen", 3.10, 7.95, 0.8, "general", "summer", [""], 2.2),
    ("CK-8003", "Titanium cook pot", "Camp Kitchen", 16.00, 44.00, 0.5, "general", "summer", [""], 1.2),
    ("CK-8004", "Insulated bottle, 32 oz", "Camp Kitchen", 9.00, 29.00, 1.0, "general", "all", [""], 3.5),
    ("CK-8005", "Soft cooler, 24 can", "Camp Kitchen", 23.00, 64.00, 2.4, "general", "summer", [""], 1.5),
    ("LGT-9001", "Rechargeable headlamp", "Lights and Safety", 11.00, 34.00, 0.3, "general", "all", [""], 3.0),
    ("LGT-9002", "Camp lantern", "Lights and Safety", 13.00, 36.00, 0.9, "general", "summer", [""], 1.4),
    ("SFT-9003", "Trail first aid kit", "Lights and Safety", 12.00, 32.00, 0.7, "general", "all", [""], 1.6),
    ("SUN-9101", "Mineral sunscreen SPF 50", "Sun and Bug", 4.20, 14.00, 0.3, "general", "summer", [""], 2.4),
    ("BUG-9102", "Insect repellent", "Sun and Bug", 3.60, 12.00, 0.3, "general", "summer", [""], 2.2),
]

# Small items people often buy two or more of at once.
MULTI_BUY = {"SOK-6002", "CK-8002", "SUN-9101", "BUG-9102", "HAT-5003", "RJK-4002"}


def sample_gtin(n: int) -> str:
    """A 14-digit GTIN with the 02 internal-use prefix and a correct check digit."""
    body = f"0200{n:09d}"
    return body + str(gtin_check_digit(body))


def catalog() -> list[Product]:
    """All 42 SKUs of Pinecrest Outfitters (30 styles, some in several sizes)."""
    out, n = [], 5000
    for style, name, cat, cost, price, wt, tax, season, sizes, _pop in _STYLES:
        for size in sizes:
            n += 1
            sku = f"{style}-{size}" if size else style
            label = f"{name}, {size}" if size else name
            out.append(Product(sku, label, cat, cost, price, style, size, wt, sample_gtin(n), tax, season))
    return out


def popularity() -> dict[str, float]:
    """How often each SKU is picked, before the season is taken into account.
    A style's popularity is shared by its sizes (M and L sell most)."""
    size_share = {"S": 0.15, "M": 0.35, "L": 0.33, "XL": 0.17,
                  "8": 0.2, "9": 0.3, "10": 0.3, "11": 0.2, "": 1.0}
    pop = {}
    for style, _n, _c, _co, _p, _w, _t, _s, sizes, base in _STYLES:
        shares = np.array([size_share.get(s, 1.0) for s in sizes])
        shares = shares / shares.sum()
        for size, share in zip(sizes, shares):
            pop[f"{style}-{size}" if size else style] = base * float(share)
    return pop


def products_frame() -> pd.DataFrame:
    return pd.DataFrame([{"sku": p.sku, "style_id": p.style_id, "name": p.name, "category": p.category,
                          "size": p.size, "unit_cost": float(p.unit_cost), "list_price": float(p.list_price),
                          "margin_pct": float(p.margin_pct), "weight_lb": float(p.weight_lb), "gtin": p.gtin,
                          "tax_code": p.tax_code, "season": p.season, "status": p.status} for p in catalog()])


def season_factor(season: str, month) -> np.ndarray:
    """How strongly a season sells in a month (1 = an average month)."""
    m = np.asarray(month, dtype=float)
    if season == "summer":
        return 1 + 0.8 * np.cos(2 * np.pi * (m - 7) / 12)
    if season == "winter":
        return 1 + 0.8 * np.cos(2 * np.pi * (m - 12.5) / 12)
    if season == "rain":       # spring and fall
        return 1 + 0.5 * np.cos(4 * np.pi * (m - 4) / 12)
    return np.ones_like(m)


# ------------------------------------------------------------------ wholesale customers
WHOLESALE_CUSTOMERS = [
    Customer("CUS-W001", "Timberline Mountain Shop", "wholesale", "MT", "Bozeman", terms_days=30,
             credit_limit=40000, tax_exempt=True),
    Customer("CUS-W002", "Wasatch Trail Supply", "wholesale", "UT", "Salt Lake City", terms_days=30,
             credit_limit=60000, tax_exempt=True, discount_pct=Decimal("0.02"), discount_days=10),
    Customer("CUS-W003", "Front Range Climbing Co.", "wholesale", "CO", "Boulder", terms_days=30,
             credit_limit=35000, tax_exempt=True),
    Customer("CUS-W004", "Hood River Paddle and Pack", "wholesale", "OR", "Hood River", terms_days=30,
             credit_limit=25000, tax_exempt=True),
    Customer("CUS-W005", "Puget Sound Trailhead", "wholesale", "WA", "Tacoma", terms_days=45,
             credit_limit=50000, tax_exempt=True, discount_pct=Decimal("0.02"), discount_days=10),
    Customer("CUS-W006", "Lake Champlain Outdoor", "wholesale", "VT", "Burlington", terms_days=30,
             credit_limit=15000, tax_exempt=True),
]


def customers_frame(customers=WHOLESALE_CUSTOMERS) -> pd.DataFrame:
    return pd.DataFrame([{"customer_id": c.customer_id, "name": c.name, "channel": c.channel,
                          "email": c.email, "city": c.city, "state": c.state, "terms_days": c.terms_days,
                          "credit_limit": float(c.credit_limit), "discount_pct": float(c.discount_pct),
                          "discount_days": c.discount_days, "tax_exempt": c.tax_exempt}
                         for c in customers])


# One large city per state, for sample addresses.
CITY = {
    "CA": "Sacramento", "TX": "Austin", "CO": "Denver", "WA": "Seattle", "NY": "Albany", "FL": "Orlando",
    "OR": "Portland", "PA": "Pittsburgh", "IL": "Chicago", "UT": "Salt Lake City", "AZ": "Phoenix",
    "NC": "Asheville", "MA": "Boston", "MI": "Grand Rapids", "MN": "Duluth", "VA": "Richmond",
    "GA": "Atlanta", "NJ": "Newark", "OH": "Columbus", "ID": "Boise", "MT": "Missoula",
    "TN": "Chattanooga", "WI": "Madison", "MD": "Baltimore", "NV": "Reno", "NM": "Santa Fe",
    "VT": "Burlington", "NH": "Concord", "ME": "Portland", "CT": "Hartford", "WY": "Jackson",
    "AK": "Anchorage", "DE": "Wilmington",
}


def web_customers(n: int = 200, seed: int = 7, start_id: int = 100001) -> list[Customer]:
    """Made-up online shoppers. Names come from the Faker library; every email
    uses example.com, a domain kept for examples, so no real person gets mail."""
    from faker import Faker
    fake = Faker("en_US")
    Faker.seed(seed)
    rng = np.random.default_rng(seed)
    states = list(STATE_WEIGHT)
    p = np.array([STATE_WEIGHT[s] for s in states], dtype=float)
    p /= p.sum()
    out = []
    for i in range(n):
        first, last = fake.first_name(), fake.last_name()
        state = states[rng.choice(len(states), p=p)]
        email = f"{first}.{last}{i % 97}@example.com".lower()
        out.append(Customer(f"CUS-{start_id + i}", f"{first} {last}", "web", state, CITY[state], email))
    return out


# ------------------------------------------------------------------ calendar and promotions
def thanksgiving(year: int) -> date:
    """US Thanksgiving: the fourth Thursday of November."""
    first = date(year, 11, 1)
    first_thu = first + timedelta(days=(3 - first.weekday()) % 7)
    return first_thu + timedelta(weeks=3)


def black_friday(year: int) -> date:
    return thanksgiving(year) + timedelta(days=1)


def cyber_monday(year: int) -> date:
    return thanksgiving(year) + timedelta(days=4)


def promotions(year: int) -> list[Promotion]:
    """The yearly promo codes of Pinecrest Outfitters."""
    tg = thanksgiving(year)
    return [
        Promotion("WELCOME10", Decimal("0.10"), date(year, 1, 1), date(year, 12, 31)),
        Promotion("RAIN15", Decimal("0.15"), date(year, 4, 8), date(year, 4, 14), ("Rain Gear",)),
        Promotion("SUMMER20", Decimal("0.20"), date(year, 7, 15), date(year, 7, 17),
                  ("Tents", "Sleeping", "Camp Kitchen", "Sun and Bug")),
        Promotion("BLACKFRIDAY25", Decimal("0.25"), tg, tg + timedelta(days=4)),
    ]


def event_multiplier(day: date) -> float:
    """How many more orders than usual arrive on a special day."""
    tg = thanksgiving(day.year)
    big = {tg: 1.8, tg + timedelta(1): 5.5, tg + timedelta(2): 2.6, tg + timedelta(3): 2.2,
           tg + timedelta(4): 4.5, tg + timedelta(5): 1.6}
    if day in big:
        return big[day]
    if day.month == 7 and 15 <= day.day <= 17:
        return 2.0
    if day.month == 4 and 8 <= day.day <= 14:
        return 1.3
    if day.month == 12:
        if day.day <= 15:
            return 1.25          # gift shopping while delivery before the holidays is safe
        if 18 <= day.day <= 25:
            return 0.8           # too late for delivery before the holidays
    return 1.0


WEEKDAY = [1.10, 1.05, 1.00, 0.95, 0.90, 0.85, 1.05]          # Monday .. Sunday
MONTH = [0.80, 0.75, 0.85, 0.95, 1.05, 1.15, 1.20, 1.00, 0.90, 0.95, 1.10, 1.40]
HOURS = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.5, 1.0, 2.0, 3.2, 3.8, 4.0, 4.0,
                  4.2, 4.0, 3.8, 3.6, 3.5, 3.6, 4.0, 4.4, 4.6, 4.0, 3.0, 1.8])


def _tax(amount: float, state: str, tax_code: str, unit_price: float) -> float:
    if tax_code == "clothing" and (state in CLOTHING_EXEMPT or
                                   (state == "NY" and unit_price < float(NY_CLOTHING_LIMIT))):
        return 0.0
    return round(amount * STATE_RATE.get(state, 0.0) / 100, 2)


def sample_orders(start="2024-01-01", end="2024-12-31", seed=24, base_per_day=110.0):
    """Web and wholesale orders of Pinecrest Outfitters for a date range.

    Returns (order_header, order_line) as DataFrames, like the two tables
    an ERP keeps for sales orders. Web orders are paid by card at checkout;
    wholesale orders are on credit terms and pay no sales tax.
    """
    rng = np.random.default_rng(seed)
    prods = {p.sku: p for p in catalog()}
    skus = list(prods)
    pop = popularity()
    base_w = np.array([pop[s] for s in skus])
    season = {m: base_w * np.array([float(season_factor(prods[s].season, m)) for s in skus])
              for m in range(1, 13)}
    states = list(STATE_WEIGHT)
    state_p = np.array([STATE_WEIGHT[s] for s in states], dtype=float)
    state_p /= state_p.sum()
    hours_p = HOURS / HOURS.sum()
    promos = {}
    headers, lines = [], []
    n_cust, cust_state = 0, []
    seq = 0
    for day in pd.date_range(start, end, freq="D").date:
        if day.year not in promos:
            promos[day.year] = promotions(day.year)
        lam = base_per_day * WEEKDAY[day.weekday()] * MONTH[day.month - 1] * event_multiplier(day)
        active = [p for p in promos[day.year] if p.start <= day <= p.end and p.code != "WELCOME10"]
        w = season[day.month] / season[day.month].sum()
        for _ in range(rng.poisson(lam)):
            seq += 1
            if n_cust == 0 or rng.random() < 0.55:      # a new customer
                n_cust += 1
                cust_state.append(states[rng.choice(len(states), p=state_p)])
                cid, new = n_cust, True
            else:                                         # someone who bought before
                cid, new = int(rng.integers(1, n_cust + 1)), False
            state = cust_state[cid - 1]
            n_lines = min(int(rng.geometric(0.55)), 5)
            picks = rng.choice(len(skus), size=n_lines, replace=False, p=w)
            promo = ""
            if active and rng.random() < (0.7 if active[0].code == "BLACKFRIDAY25" else 0.55):
                promo = active[0].code
            elif new and rng.random() < 0.35:
                promo = "WELCOME10"
            code = next((p for p in promos[day.year] if p.code == promo), None)
            oid = f"SO-{day.year % 100:02d}{seq:06d}"
            merch = disc = tax = 0.0
            for ln, i in enumerate(picks, 1):
                p = prods[skus[i]]
                qty = int(rng.integers(2, 5)) if p.sku in MULTI_BUY and rng.random() < 0.35 else \
                    (2 if rng.random() < 0.06 else 1)
                lp = float(p.list_price)
                pct = float(code.pct_off) if code and code.applies(p, day) else 0.0
                up = round(lp * (1 - pct), 2)
                amt = round(up * qty, 2)
                t = _tax(amt, state, p.tax_code, up)
                merch += amt
                disc += round(lp * qty - amt, 2)
                tax += t
                lines.append((oid, ln, p.sku, p.category, qty, lp, pct, up, amt, float(p.unit_cost), t))
            hour = int(rng.choice(24, p=hours_p))
            ts = pd.Timestamp(day) + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
            ship = 0.0 if merch >= 99 else 7.95
            headers.append((oid, day, ts, "web", f"CUS-{100000 + cid}", new, state, REGION[state],
                            "RNO" if state in WEST else "DEN", promo, round(merch, 2), round(disc, 2),
                            ship, round(tax, 2), round(merch + ship + tax, 2)))
    _add_wholesale(rng, prods, start, end, headers, lines)
    oh = pd.DataFrame(headers, columns=["order_id", "order_date", "order_ts", "channel", "customer_id",
                                        "new_customer", "ship_to_state", "region", "ship_from", "promo_code",
                                        "merchandise", "discount", "shipping", "tax", "total"])
    ol = pd.DataFrame(lines, columns=["order_id", "line_no", "sku", "category", "qty", "list_price",
                                      "discount_pct", "unit_price", "amount", "unit_cost", "tax"])
    oh["order_date"] = pd.to_datetime(oh.order_date)
    return oh.sort_values(["order_ts", "order_id"]).reset_index(drop=True), ol


def _add_wholesale(rng, prods, start, end, headers, lines):
    """Each shop orders about every two weeks, more before its busy seasons."""
    seq = 0
    skus = list(prods)
    for c in WHOLESALE_CUSTOMERS:
        day = pd.Timestamp(start) + pd.Timedelta(days=int(rng.integers(0, 14)))
        while day <= pd.Timestamp(end):
            d = day.date()
            seq += 1
            oid = f"SO-W{d.year % 100:02d}{seq:04d}"
            pre = d.month + 2 if d.month <= 10 else d.month - 10    # shops buy two months ahead
            w = np.array([float(season_factor(prods[s].season, pre)) for s in skus])
            w = w / w.sum()
            picks = rng.choice(len(skus), size=int(rng.integers(6, 15)), replace=False, p=w)
            merch = 0.0
            for ln, i in enumerate(picks, 1):
                p = prods[skus[i]]
                qty = 6 * int(rng.integers(1, 5))
                up = round(float(p.list_price) * 0.55, 2)
                amt = round(up * qty, 2)
                merch += amt
                lines.append((oid, ln, p.sku, p.category, qty, float(p.list_price), 0.0, up, amt,
                              float(p.unit_cost), 0.0))
            ts = day + pd.Timedelta(hours=int(rng.integers(8, 17)))
            headers.append((oid, d, ts, "wholesale", c.customer_id, False, c.state, REGION[c.state],
                            "RNO" if c.state in WEST else "DEN", "", round(merch, 2), 0.0, 0.0, 0.0,
                            round(merch, 2)))
            day += pd.Timedelta(days=int(rng.integers(10, 19)))


# ------------------------------------------------------------------ a fresh company
def opening_stock() -> pd.DataFrame:
    """Units on the shelf on the first day: about eight weeks of normal sales,
    60% in Denver and 40% in Reno."""
    pop = popularity()
    rows = []
    for p in catalog():
        units = int(round(pop[p.sku] * 160 / 5)) * 5 + 20
        rows.append((p.sku, "DEN", int(round(units * 0.6))))
        rows.append((p.sku, "RNO", int(round(units * 0.4))))
    return pd.DataFrame(rows, columns=["sku", "location", "qty"])


def new_pinecrest(opening_date: date = date(2024, 1, 1), cash=750_000, equipment=400_000):
    """A fresh Pinecrest Outfitters: a ledger with opening balances and an
    order to cash module with the catalog, the wholesale shops, the year's
    promo codes and the opening stock loaded.

    Returns (gl, o2c). Chapters from part 2 on start with this, so they do
    not repeat the same set-up lines.
    """
    from erp_gl import JournalEntry, Ledger
    from .o2c import OrderToCash

    gl = Ledger(chart=pinecrest_chart(), company=COMPANY, business_unit=BUSINESS_UNIT)
    o2c = OrderToCash(gl)
    for p in catalog():
        o2c.add_product(p)
    for c in WHOLESALE_CUSTOMERS:
        o2c.add_customer(c)
    for promo in promotions(opening_date.year):
        o2c.add_promotion(promo)
    stock_value = Decimal("0")
    for r in opening_stock().itertuples():
        o2c.receive_stock(r.sku, r.location, r.qty, post=False)
        stock_value += o2c.products[r.sku].unit_cost * r.qty
    opening = (JournalEntry(opening_date, "Opening balances", source="GL", reference="OPEN")
               .debit("1000", cash).debit("1300", stock_value).debit("1500", equipment)
               .credit("3000", Decimal(cash + equipment) + stock_value))
    gl.post(opening)
    return gl, o2c

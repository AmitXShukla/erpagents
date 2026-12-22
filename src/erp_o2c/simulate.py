"""Three years of sample data for Pinecrest Outfitters (2023 to 2025).

IMPORTANT: everything here is made up. The simulator builds numbers that
*behave* like the data of a real online outdoor store, so the analytics
and machine learning chapters have something realistic to work on:

- weather for five US regions, every day: temperature, rain and snow;
- a calendar of holidays, retail events (Black Friday, Cyber Monday,
  the summer sale) and local outdoor events;
- shoppers who come back (or not) at their own pace, from different
  marketing channels and devices;
- orders whose product mix follows the season *and* the weather: rain
  gear on rainy days, down jackets in cold snaps, snowshoes after snow;
- stock in two fulfillment centers, reorders to suppliers, stockouts and
  backorders;
- warehouse capacity, carrier transit times and delays, so some parcels
  arrive late;
- returns, a little card fraud and chargebacks;
- six wholesale shops with their own payment habits;
- a daily web funnel (sessions, carts, checkouts) and monthly marketing spend.

`simulate_pinecrest()` returns a SimulationResult whose `.tables` are
pandas DataFrames, shaped like the tables of a real ERP and shop
platform. `build_ledger(sim)` posts monthly summary entries into a
general ledger from book 1. With the same seed you always get the same data.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import REGION, WEST, zone
from .sample_data import (BUSINESS_UNIT, COMPANY, HOURS, MONTH, MULTI_BUY, STATE_WEIGHT, WEEKDAY,
                          WHOLESALE_CUSTOMERS, black_friday, catalog, cyber_monday, event_multiplier,
                          pinecrest_chart, popularity, promotions, season_factor, thanksgiving)
from .tax import CLOTHING_EXEMPT, NY_CLOTHING_LIMIT, STATE_RATE

REGIONS = ["West", "Mountain", "Midwest", "South", "Northeast"]

# Climate of each region (degrees Fahrenheit, chance of rain or snow on a day).
#            mean  swing  wet_season_month  base_wet  wet_swing
CLIMATE = {
    "West":      (60, 14, 1, 0.22, 0.16),    # wet winters, dry summers
    "Mountain":  (49, 23, 5, 0.22, 0.06),
    "Midwest":   (50, 25, 6, 0.30, 0.06),
    "South":     (66, 16, 7, 0.30, 0.08),
    "Northeast": (52, 22, 4, 0.33, 0.04),
}

CAPACITY = {"DEN": 1200, "RNO": 800}        # orders a fulfillment center can ship per day
LEAD_DAYS = {"Tents": 28, "Sleeping": 28, "Packs": 21, "Rain Gear": 21, "Insulation": 35, "Footwear": 30,
             "Snow": 35, "Camp Kitchen": 14, "Lights and Safety": 14, "Sun and Bug": 10}
RETURN_RATE = {"Footwear": 0.12, "Insulation": 0.10, "Rain Gear": 0.08, "Tents": 0.06}
CHANNELS = ["search", "social", "email", "referral", "direct"]
CHANNEL_P = [0.35, 0.25, 0.12, 0.10, 0.18]
FRAUD_RATE = 0.005
EXPRESS_PRICE = 19.95

# How each wholesale shop pays: (chance of taking the early discount, mean days late, spread).
WHOLESALE_HABITS = {
    "CUS-W001": (0.00, 6, 5), "CUS-W002": (0.75, 0, 3), "CUS-W003": (0.00, 1, 3),
    "CUS-W004": (0.00, 9, 6), "CUS-W005": (0.45, 8, 5), "CUS-W006": (0.00, 16, 8),
}
# Hood River Paddle and Pack gets into trouble in 2025 and stops paying in the autumn.
TROUBLED_SHOP, TROUBLE_START, STOP_PAYING = "CUS-W004", date(2025, 3, 1), date(2025, 9, 1)


@dataclass
class SimulationResult:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    seed: int = 2023
    start: date = date(2023, 1, 1)
    end: date = date(2025, 12, 31)

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    def save_csv(self, folder) -> list[Path]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = []
        for name, df in self.tables.items():
            p = folder / f"{name}.csv"
            df.to_csv(p, index=False)
            out.append(p)
        return out

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"table": k, "rows": len(v), "columns": len(v.columns)}
                             for k, v in self.tables.items()])


def load_csv(folder) -> SimulationResult:
    folder = Path(folder)
    tables = {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))}
    for df in tables.values():
        for c in df.columns:
            if c.endswith("_date") or c in ("date", "week", "first_order_date"):
                df[c] = pd.to_datetime(df[c])
    return SimulationResult(tables)


# ====================================================================== calendar
def us_holidays(year: int) -> dict[date, str]:
    """US federal holidays (the date they are observed is not shifted here)."""
    def nth(month, weekday, n):
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)

    def last(month, weekday):
        d = date(year, month + 1, 1) - timedelta(days=1)
        return d - timedelta(days=(d.weekday() - weekday) % 7)
    return {
        date(year, 1, 1): "New Year's Day", nth(1, 0, 3): "Martin Luther King Jr. Day",
        nth(2, 0, 3): "Presidents' Day", last(5, 0): "Memorial Day", date(year, 6, 19): "Juneteenth",
        date(year, 7, 4): "Independence Day", nth(9, 0, 1): "Labor Day", nth(10, 0, 2): "Columbus Day",
        date(year, 11, 11): "Veterans Day", thanksgiving(year): "Thanksgiving",
        date(year, 12, 25): "Christmas Day",
    }


def build_calendar(start: date, end: date) -> pd.DataFrame:
    rows = []
    hol = {}
    for y in range(start.year, end.year + 1):
        hol.update(us_holidays(y))
    for d in pd.date_range(start, end).date:
        tg = thanksgiving(d.year)
        event = ""
        if d == black_friday(d.year):
            event = "Black Friday"
        elif d == cyber_monday(d.year):
            event = "Cyber Monday"
        elif tg < d < cyber_monday(d.year):
            event = "Cyber weekend"
        elif d.month == 7 and 15 <= d.day <= 17:
            event = "Summer Trail Sale"
        elif d.month == 4 and 8 <= d.day <= 14:
            event = "Rain Ready Week"
        elif d.month == 12 and 18 <= d.day <= 24:
            event = "Too late for holiday delivery"
        rows.append({"date": pd.Timestamp(d), "weekday": d.strftime("%a"), "is_weekend": d.weekday() >= 5,
                     "holiday": hol.get(d, ""), "retail_event": event,
                     "demand_multiplier": event_multiplier(d)})
    return pd.DataFrame(rows)


def build_local_events(rng, start: date, end: date) -> pd.DataFrame:
    """Outdoor festivals, trail races and gear swaps: about four a year per region."""
    kinds = [("Trail running race", "summer", ("Footwear", "Packs", "Camp Kitchen")),
             ("Outdoor gear expo", "all", ("Tents", "Packs", "Sleeping")),
             ("Ski and snowshoe festival", "winter", ("Snow", "Insulation")),
             ("Camping and music festival", "summer", ("Tents", "Sleeping", "Camp Kitchen", "Sun and Bug"))]
    rows = []
    for y in range(start.year, end.year + 1):
        for r in REGIONS:
            for _ in range(4):
                name, season, cats = kinds[int(rng.integers(0, len(kinds)))]
                months = {"summer": range(5, 10), "winter": [1, 2, 3, 12], "all": range(1, 13)}[season]
                m = int(rng.choice(list(months)))
                d = date(y, m, int(rng.integers(1, 28)))
                if start <= d <= end:
                    rows.append({"date": pd.Timestamp(d), "region": r, "event": name,
                                 "categories": ", ".join(cats)})
    return pd.DataFrame(rows).sort_values(["date", "region"]).reset_index(drop=True)


# ====================================================================== weather
def build_weather(rng, start: date, end: date) -> pd.DataFrame:
    """Daily weather per region: temperature with a seasonal curve plus
    weather systems that last a few days, rain or snow, and how far the
    temperature is from normal for that day of the year."""
    days = pd.date_range(start, end)
    doy = days.dayofyear.values
    out = []
    for r in REGIONS:
        mean, swing, wet_m, wet_base, wet_swing = CLIMATE[r]
        normal = mean - swing * np.cos(2 * np.pi * (doy - 20) / 365.25)
        noise = np.zeros(len(days))
        e = rng.normal(0, 4.2, len(days))
        for i in range(1, len(days)):
            noise[i] = 0.75 * noise[i - 1] + e[i]      # weather systems last a few days
        temp = normal + noise
        p_wet = np.clip(wet_base + wet_swing * np.cos(2 * np.pi * (days.month.values - wet_m) / 12), 0.03, 0.8)
        wet = np.zeros(len(days), dtype=bool)
        for i in range(len(days)):                       # wet days come in runs
            p = p_wet[i] * (1.9 if i and wet[i - 1] else 0.7)
            wet[i] = rng.random() < min(p, 0.9)
        precip = np.where(wet, rng.exponential(0.32, len(days)), 0.0)
        snow = wet & (temp < 33)
        out.append(pd.DataFrame({"date": days, "region": r, "temp_f": temp.round(1),
                                 "normal_temp_f": normal.round(1), "temp_anomaly_f": noise.round(1),
                                 "precip_in": precip.round(2), "rain": wet & ~snow, "snow": snow}))
    return pd.concat(out, ignore_index=True)


# ====================================================================== the simulation
def _weather_mult(categories: np.ndarray, w: dict, w_prev: dict, nice_weekend: bool) -> np.ndarray:
    """Multiplier for each product's chance of being picked, from the weather."""
    m = np.ones(len(categories))
    cold = max(0.0, -w["temp_anomaly_f"])
    hot = max(0.0, w["temp_f"] - 85)
    m[categories == "Rain Gear"] *= 1 + 1.6 * w["rain"] + 0.8 * w_prev["rain"]
    m[categories == "Insulation"] *= 1 + 0.05 * cold + 0.5 * w["snow"]
    m[categories == "Snow"] *= 1 + 2.2 * w["snow"] + 1.0 * w_prev["snow"] + 0.03 * cold
    m[np.isin(categories, ["Sun and Bug", "Camp Kitchen"])] *= 1 + 0.035 * hot
    if nice_weekend:
        m[np.isin(categories, ["Tents", "Sleeping", "Camp Kitchen"])] *= 1.25
    return m


def _tax(amount: float, state: str, tax_code: str, unit_price: float, exempt: bool) -> float:
    if exempt:
        return 0.0
    if tax_code == "clothing" and (state in CLOTHING_EXEMPT or
                                   (state == "NY" and unit_price < float(NY_CLOTHING_LIMIT))):
        return 0.0
    return round(amount * STATE_RATE.get(state, 0.0) / 100, 2)


def _transit_days(z: int, express: bool) -> int:
    if express:
        return 1 if z <= 4 else 2
    return {2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4, 8: 5}[z]


def _next_business_day(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() == 6:          # the warehouses do not ship on Sundays
        d += timedelta(days=1)
    return d


def simulate_pinecrest(seed: int = 2023, start: str | date = "2023-01-01", end: str | date = "2025-12-31",
                       base_per_day: float = 78.0, growth: float = 0.14) -> SimulationResult:
    """Simulate Pinecrest Outfitters day by day. About 10 to 20 seconds for three years."""
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    rng = np.random.default_rng(seed)
    prods = catalog()
    P = len(prods)
    skus = np.array([p.sku for p in prods])
    cats = np.array([p.category for p in prods])
    price = np.array([float(p.list_price) for p in prods])
    cost0 = np.array([float(p.unit_cost) for p in prods])
    weight = np.array([float(p.weight_lb) for p in prods])
    taxcode = [p.tax_code for p in prods]
    pop = np.array([popularity()[s] for s in skus])
    season = {m: np.array([float(season_factor(p.season, m)) for p in prods]) for m in range(1, 13)}
    multi = np.array([s in MULTI_BUY for s in skus])
    expensive = price >= 140

    calendar = build_calendar(start, end)
    events = build_local_events(rng, start, end)
    weather = build_weather(rng, start, end)
    wx = {(r.date.date(), r.region): r._asdict() for r in weather.itertuples(index=False)}
    ev = defaultdict(list)
    for e in events.itertuples(index=False):
        for k in (0, 1):                                    # people buy the day before, too
            ev[(e.date.date() - timedelta(days=k), e.region)].append(e.categories.split(", "))

    states = list(STATE_WEIGHT)
    st_region = {s: REGION[s] for s in states}
    reg_states = {r: [s for s in states if st_region[s] == r] for r in REGIONS}
    reg_w = {r: np.array([STATE_WEIGHT[s] for s in reg_states[r]], float) for r in REGIONS}
    reg_share = np.array([reg_w[r].sum() for r in REGIONS])
    reg_share /= reg_share.sum()
    hours_p = HOURS / HOURS.sum()
    promo_by_year = {y: {p.code: p for p in promotions(y)} for y in range(start.year, end.year + 1)}

    # ---------------- stock: opening stock = about 9 weeks of an average week
    avg_daily = base_per_day * 1.55 * pop / pop.sum()       # about 1.55 units per order
    stock = {}
    for loc, share in (("DEN", 0.6), ("RNO", 0.4)):
        stock[loc] = np.ceil(avg_daily * 63 * share).astype(int) + 10
    opening_stock = pd.DataFrame([{"sku": skus[i], "location": loc, "qty": int(stock[loc][i]),
                                   "unit_cost": cost0[i]} for loc in stock for i in range(P)])
    on_order = {loc: np.zeros(P, int) for loc in stock}
    incoming = defaultdict(list)                            # day -> [(loc, i, qty, po_id, cost)]
    backlog = {loc: defaultdict(deque) for loc in stock}    # sku index -> waiting order line refs
    demand_hist = {loc: deque(maxlen=28) for loc in stock}  # daily units demanded, per location
    for loc in stock:
        demand_hist[loc].append(np.zeros(P))

    # ---------------- customers
    cust_state, cust_first, cust_channel, cust_device, cust_prop, cust_last = [], [], [], [], [], []

    headers, lines, sessions_rows, receipts, stock_rows = [], [], [], [], []
    chargebacks = []
    ship_queue = {loc: [] for loc in stock}                 # (order_id, first day it may ship)
    rec_idx: dict[str, int] = {}
    return_arrivals = defaultdict(list)                     # day -> returned lines coming back
    returns = []
    order_state = {}                                        # order_id -> dict(lines open, loc, ...)
    seq = 0
    po_seq = 0
    days = pd.date_range(start, end).date
    first_day = days[0]

    for day in days:
        yr_frac = (day - first_day).days / 365.25
        promos = promo_by_year[day.year]
        active = [p for c, p in promos.items() if c != "WELCOME10" and p.start <= day <= p.end]
        bf_window = any(p.code == "BLACKFRIDAY25" for p in active)
        m = day.month
        lam_total = base_per_day * (1 + growth) ** yr_frac * WEEKDAY[day.weekday()] * MONTH[m - 1] \
            * event_multiplier(day)
        demand_today = {loc: np.zeros(P) for loc in stock}

        # ---------- arrivals from suppliers
        for loc, i, qty, po_id, c in incoming.pop(day, []):
            stock[loc][i] += qty
            on_order[loc][i] -= qty
            receipts[rec_idx[po_id]]["receipt_date"] = pd.Timestamp(day)
            q = backlog[loc][i]
            while q and stock[loc][i] > 0:                  # fill backorders, first come first served
                ref = q[0]
                st_ = order_state.get(ref[0])
                if st_ is None:
                    q.popleft()
                    continue
                need = st_["waiting"].get((i, ref[1]), 0)
                take = min(need, stock[loc][i])
                stock[loc][i] -= take
                st_["waiting"][(i, ref[1])] = need - take
                if need - take == 0:
                    del st_["waiting"][(i, ref[1])]
                    q.popleft()
                if not st_["waiting"]:
                    ship_queue[loc].append((ref[0], day))

        # ---------- customer returns arrive: inspect, restock the good ones
        for loc, oid, ol_ in return_arrivals.pop(day, []):
            i = ol_[12]
            sized = ol_[2].rsplit("-", 1)[-1] in ("S", "M", "L", "XL", "8", "9", "10", "11")
            if sized and rng.random() < 0.7:
                reason = "wrong size"
            else:
                reason = str(rng.choice(["changed mind", "damaged", "not as described", "arrived late"],
                                        p=[0.5, 0.2, 0.2, 0.1]))
            condition = "damaged" if reason == "damaged" or rng.random() < 0.08 else "resaleable"
            if condition == "resaleable":
                stock[loc][i] += 1
            tax1 = round(ol_[10] / ol_[4], 2)
            returns.append({"rma_id": f"RMA-{len(returns) + 1:06d}", "order_id": oid, "line_no": ol_[1],
                            "sku": ol_[2], "category": ol_[3], "qty_returned": 1, "unit_price": ol_[7],
                            "unit_cost": ol_[9], "refund_amount": round(ol_[7] + tax1, 2), "refund_tax": tax1,
                            "return_date": pd.Timestamp(day), "reason": reason, "condition": condition,
                            "location": loc})

        # ---------- web orders, region by region
        n_reg = rng.multinomial(rng.poisson(lam_total), reg_share)
        n_cust = len(cust_state)
        rw_sum = 0.0
        # returning shoppers: chance ~ personal pace x how recently they bought
        if n_cust:
            lastd = np.array(cust_last)
            prop = np.array(cust_prop)
            gap = (day - first_day).days - lastd
            rw = prop * np.exp(-gap / 240.0) * (gap > 3)
            rw_cdf = np.cumsum(rw)
            rw_sum = rw_cdf[-1]
        for ri, region in enumerate(REGIONS):
            k = int(n_reg[ri])
            if not k:
                continue
            w = wx[(day, region)]
            w_prev = wx.get((day - timedelta(days=1), region), w)
            # On a dry, mild Thursday or Friday people buy camping gear for the weekend ahead.
            nice = day.weekday() in (3, 4) and not w["rain"] and 60 <= w["temp_f"] <= 85
            weights = pop * season[m] * _weather_mult(cats, w, w_prev, nice)
            for cl in ev.get((day, region), []):
                weights = weights * np.where(np.isin(cats, cl), 1.6, 1.0)
            k = int(round(k * (1 + 0.06 * w["rain"] + 0.12 * w["snow"]) * (1.2 if ev.get((day, region)) else 1)))
            weights = weights / weights.sum()
            st_list, st_w = reg_states[region], reg_w[region] / reg_w[region].sum()
            for _ in range(k):
                seq += 1
                fraud = rng.random() < FRAUD_RATE
                new = fraud or n_cust == 0 or rw_sum == 0 or rng.random() < max(0.62 - 0.08 * yr_frac, 0.42)
                if new:
                    cid = len(cust_state)
                    cust_state.append(st_list[rng.choice(len(st_list), p=st_w)])
                    cust_first.append(day)
                    cust_channel.append(CHANNELS[rng.choice(5, p=CHANNEL_P)])
                    cust_device.append("mobile" if rng.random() < 0.6 else "desktop")
                    cust_prop.append(float(rng.gamma(0.9, 1.0)))
                    cust_last.append((day - first_day).days)
                else:
                    cid = int(np.searchsorted(rw_cdf, rng.random() * rw_sum, side="right"))
                    cust_last[cid] = (day - first_day).days
                state = cust_state[cid]
                device = cust_device[cid] if rng.random() < 0.8 else ("desktop" if cust_device[cid] == "mobile" else "mobile")
                n_lines = min(int(rng.geometric(0.55)), 5)
                if fraud:
                    pw = weights * np.where(expensive, 6.0, 0.3)
                    picks = rng.choice(P, size=min(n_lines + 1, 4), replace=False, p=pw / pw.sum())
                else:
                    picks = rng.choice(P, size=n_lines, replace=False, p=weights)
                promo = ""
                if active and rng.random() < (0.7 if bf_window else 0.55):
                    promo = active[0].code
                elif new and rng.random() < 0.35:
                    promo = "WELCOME10"
                code = promos.get(promo)
                hour = int(rng.integers(0, 6)) if fraud and rng.random() < 0.5 else int(rng.choice(24, p=hours_p))
                express = rng.random() < (0.55 if fraud else 0.08)
                bill_state = state if (rng.random() > (0.7 if fraud else 0.04)) else \
                    states[int(rng.integers(0, len(states)))]
                home = "RNO" if state in WEST else "DEN"
                oid = f"SO-{day.year % 100:02d}{seq:06d}"
                merch = disc = tax = 0.0
                order_lines = []
                for ln, i in enumerate(picks, 1):
                    qty = int(rng.integers(2, 4)) if fraud else \
                        (int(rng.integers(2, 5)) if multi[i] and rng.random() < 0.35 else (2 if rng.random() < 0.06 else 1))
                    lp = price[i]
                    pct = float(code.pct_off) if code and code.applies(prods[i], day) else 0.0
                    up = round(lp * (1 - pct), 2)
                    amt = round(up * qty, 2)
                    t = _tax(amt, state, taxcode[i], up, False)
                    merch += amt
                    disc += round(lp * qty - amt, 2)
                    tax += t
                    order_lines.append([oid, ln, skus[i], cats[i], qty, lp, pct, up, amt, cost0[i], t, 0, i])
                # pick the location: home if it can fill everything, else the other, else home
                other = "DEN" if home == "RNO" else "RNO"
                loc = home
                if not all(stock[home][ol[12]] >= ol[4] for ol in order_lines) and \
                        all(stock[other][ol[12]] >= ol[4] for ol in order_lines):
                    loc = other
                waiting = {}
                for ol in order_lines:
                    i, qty = ol[12], ol[4]
                    demand_today[loc][i] += qty
                    take = min(qty, stock[loc][i])
                    stock[loc][i] -= take
                    short = qty - take
                    if short:
                        if rng.random() < 0.5 or fraud:          # the shopper waits for new stock
                            waiting[(i, ol[1])] = short
                            backlog[loc][i].append((oid, ol[1]))
                        else:                                     # the shopper cancels that line
                            ol[11] = short
                            ol[8] = round(ol[7] * (qty - short), 2)
                            ol[10] = _tax(ol[8], state, taxcode[i], ol[7], False)
                merch = round(sum(ol[8] for ol in order_lines), 2)
                tax = round(sum(ol[10] for ol in order_lines), 2)
                if merch == 0:
                    status = "cancelled"
                else:
                    status = "open"
                ship_chg = EXPRESS_PRICE if express else (0.0 if merch >= 99 else 7.95)
                if merch == 0:
                    ship_chg = 0.0
                ts = pd.Timestamp(day) + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
                z = zone(loc, state)
                promised = _next_business_day(day) if hour >= 14 else day
                promised = promised + timedelta(days=_transit_days(z, express) + 1)
                headers.append({"order_id": oid, "order_date": pd.Timestamp(day), "order_ts": ts,
                                "channel": "web", "customer_id": f"CUS-{200001 + cid}", "new_customer": new,
                                "device": device, "ship_to_state": state, "bill_to_state": bill_state,
                                "region": region, "ship_from": loc, "promo_code": promo,
                                "shipping_method": "express" if express else "standard",
                                "merchandise": merch, "discount": round(disc, 2), "shipping": ship_chg,
                                "tax": tax, "total": round(merch + ship_chg + tax, 2),
                                "status": status, "promised_date": pd.Timestamp(promised),
                                "is_fraud": fraud})
                for ol in order_lines:
                    lines.append(ol[:12])
                if status == "cancelled":
                    continue
                order_state[oid] = {"loc": loc, "waiting": waiting, "day": day, "hour": hour,
                                    "express": express, "state": state, "region": region, "fraud": fraud,
                                    "lines": order_lines, "zone": z, "web": True}
                if not waiting:
                    ship_queue[loc].append((oid, day if hour < 14 else day + timedelta(days=1)))

        # ---------- wholesale orders (each shop about every two weeks)
        if day.weekday() < 5:
            for c in WHOLESALE_CUSTOMERS:
                if rng.random() > 1 / 9:
                    continue
                if c.customer_id == TROUBLED_SHOP and day >= STOP_PAYING:
                    continue                                    # on hold: no more orders
                seq += 1
                pre = (m + 1) % 12 + 1
                ww = pop * season[pre]
                picks = rng.choice(P, size=int(rng.integers(5, 13)), replace=False, p=ww / ww.sum())
                oid = f"SO-W{day.year % 100:02d}{seq:06d}"
                loc = "RNO" if c.state in WEST else "DEN"
                order_lines, waiting = [], {}
                for ln, i in enumerate(picks, 1):
                    qty = 6 * int(rng.integers(1, 4))
                    up = round(price[i] * 0.55, 2)
                    order_lines.append([oid, ln, skus[i], cats[i], qty, price[i], 0.0, up, round(up * qty, 2),
                                        cost0[i], 0.0, 0, i])
                    demand_today[loc][i] += qty
                    take = min(qty, stock[loc][i])
                    stock[loc][i] -= take
                    if qty - take:
                        waiting[(i, ln)] = qty - take
                        backlog[loc][i].append((oid, ln))
                merch = round(sum(ol[8] for ol in order_lines), 2)
                headers.append({"order_id": oid, "order_date": pd.Timestamp(day),
                                "order_ts": pd.Timestamp(day) + pd.Timedelta(hours=int(rng.integers(8, 17))),
                                "channel": "wholesale", "customer_id": c.customer_id, "new_customer": False,
                                "device": "edi", "ship_to_state": c.state, "bill_to_state": c.state,
                                "region": REGION[c.state], "ship_from": loc, "promo_code": "",
                                "shipping_method": "freight", "merchandise": merch, "discount": 0.0,
                                "shipping": 0.0, "tax": 0.0, "total": merch, "status": "open",
                                "promised_date": pd.Timestamp(day + timedelta(days=7)), "is_fraud": False})
                for ol in order_lines:
                    lines.append(ol[:12])
                order_state[oid] = {"loc": loc, "waiting": waiting, "day": day, "hour": 12, "express": False,
                                    "state": c.state, "region": REGION[c.state], "fraud": False,
                                    "lines": order_lines, "zone": zone(loc, c.state), "web": False,
                                    "customer": c}
                if not waiting:
                    ship_queue[loc].append((oid, day))

        # ---------- ship what the warehouses can handle today
        if day.weekday() != 6:
            for loc in ship_queue:
                cap = int(CAPACITY[loc] * (1 + 0.1 * yr_frac))
                ready = [e for e in ship_queue[loc] if e[1] <= day]
                later = [e for e in ship_queue[loc] if e[1] > day]
                go, ship_queue[loc] = ready[:cap], ready[cap:] + later
                for oid, _ready in go:
                    st_ = order_state[oid]
                    st_["ship_date"] = day
                    transit = _transit_days(st_["zone"], st_["express"])
                    # carrier delays: snow on the way, and holiday peak volume
                    dest = st_["region"]
                    for k in range(transit):
                        dw = wx.get((day + timedelta(days=k), dest))
                        if dw and dw["snow"] and rng.random() < 0.6:
                            transit += 1
                    if day.month == 12 and day.day <= 23 and rng.random() < 0.35:
                        transit += 1
                    if rng.random() < 0.03:
                        transit += int(rng.integers(1, 4))      # lost scans, wrong depot ...
                    st_["delivery_date"] = day + timedelta(days=transit)
                    st_["weight"] = float(sum(weight[ol[12]] * (ol[4] - ol[11]) for ol in st_["lines"]))
                    if st_["web"] and not st_["fraud"]:
                        holiday = (st_["day"].month == 12 and st_["day"].day <= 24) or \
                                  (st_["day"].month == 11 and st_["day"].day >= 15)
                        for ol_ in st_["lines"]:
                            if ol_[4] - ol_[11] <= 0:
                                continue
                            p_ret = RETURN_RATE.get(ol_[3], 0.04) * (1.35 if holiday else 1.0)
                            if rng.random() < p_ret:
                                back = st_["delivery_date"] + timedelta(days=int(rng.integers(4, 28)))
                                return_arrivals[back].append((loc, oid, ol_))

        # ---------- reorder every Monday: order up to 8 weeks of recent demand (10 before winter)
        for loc in stock:
            demand_hist[loc].append(demand_today[loc])
        if day.weekday() == 0:
            for loc in stock:
                recent = np.mean(np.array(demand_hist[loc]), axis=0)
                nxt = season[(m % 12) + 1] / np.maximum(season[m], 0.2)
                fc = recent * np.clip(nxt, 0.6, 1.8)
                weeks = 10 if m in (9, 10) else 8
                for i in range(P):
                    lead = LEAD_DAYS[cats[i]]
                    rop = fc[i] * (lead + 10)
                    pos = stock[loc][i] + on_order[loc][i] - sum(backlog_need(backlog[loc][i], order_state, i))
                    if pos < rop:
                        qty = int(np.ceil(max(fc[i] * 7 * weeks - pos, 12) / 6) * 6)
                        po_seq += 1
                        po_id = f"PO-{po_seq:06d}"
                        delay = lead + int(rng.normal(0, lead * 0.15))
                        if rng.random() < 0.06:
                            delay += int(rng.integers(7, 21))   # the supplier is late
                        arrive = day + timedelta(days=max(delay, 5))
                        c = round(cost0[i], 2)                     # standard cost
                        incoming[arrive].append((loc, i, qty, po_id, c))
                        on_order[loc][i] += qty
                        receipts.append({"po_id": po_id, "sku": skus[i], "location": loc,
                                         "order_date": pd.Timestamp(day), "expected_date": pd.Timestamp(day + timedelta(days=lead)),
                                         "receipt_date": pd.NaT, "qty": qty, "unit_cost": c})
                        rec_idx[po_id] = len(receipts) - 1
        if day.weekday() == 6:
            for loc in stock:
                for i in range(P):
                    stock_rows.append((pd.Timestamp(day), skus[i], loc, int(stock[loc][i]), int(on_order[loc][i])))

        # ---------- daily web funnel per device
        todays = [h for h in headers[-3000:] if h["order_date"] == pd.Timestamp(day) and h["channel"] == "web"]
        for dev, cr in (("mobile", 0.019), ("desktop", 0.036)):
            orders_d = sum(1 for h in todays if h["device"] == dev)
            boost = (1.35 if bf_window else 1.0) * (1.12 if active else 1.0)
            conv = cr * boost * rng.normal(1, 0.06)
            sessions = int(round(max(orders_d, 1) / conv))
            checkout = int(round(orders_d / min(0.95, rng.normal(0.62 if dev == "desktop" else 0.52, 0.03))))
            carts = int(round(checkout / rng.normal(0.47 if dev == "desktop" else 0.38, 0.02)))
            views = int(round(sessions * rng.normal(0.62, 0.02)))
            sessions_rows.append({"date": pd.Timestamp(day), "device": dev, "sessions": sessions,
                                  "product_views": views, "add_to_cart": max(carts, checkout),
                                  "checkout_started": max(checkout, orders_d), "orders": orders_d})

    # receipts list was built with an index: map arrivals onto rows
    rec = pd.DataFrame(receipts)

    # ====================================================== after the loop: shipments, returns, money
    shipped = {o: s for o, s in order_state.items() if "ship_date" in s}
    ship_rows, pay_rows = [], []
    carrier_names = {True: "UPS 2nd Day Air", False: "UPS Ground"}
    for oid, s in shipped.items():
        cost = sum(ol[9] * (ol[4] - ol[11]) for ol in s["lines"])
        ship_rows.append({"order_id": oid, "ship_date": pd.Timestamp(s["ship_date"]), "location": s["loc"],
                          "carrier": "Freight" if not s["web"] else carrier_names[s["express"]],
                          "zone": s["zone"], "weight_lb": round(s["weight"], 1),
                          "carrier_cost": round((6.5 + 0.9 * s["zone"] + max(s["weight"], 1) * (0.45 + 0.08 * s["zone"]))
                                                * (2.2 if s["express"] else 1.0), 2) if s["web"] else
                          round(45 + 0.25 * s["weight"], 2),
                          "delivery_date": pd.Timestamp(s["delivery_date"]), "cogs": round(cost, 2)})
    shipments = pd.DataFrame(ship_rows)
    oh = pd.DataFrame(headers)
    ol = pd.DataFrame(lines, columns=["order_id", "line_no", "sku", "category", "qty", "list_price",
                                      "discount_pct", "unit_price", "amount", "unit_cost", "tax", "qty_cancelled"])
    oh = oh.merge(shipments[["order_id", "ship_date", "delivery_date"]], on="order_id", how="left")
    oh.loc[oh.ship_date.notna(), "status"] = "shipped"
    oh.loc[(oh.status == "open"), "status"] = "backordered"
    oh["late"] = oh.delivery_date > oh.promised_date

    # ---------- card payments: captured at shipping, paid out two business days later
    web_ship = oh[(oh.channel == "web") & oh.ship_date.notna()]
    pay = pd.DataFrame({"payment_id": "PMT-" + web_ship.order_id.str[3:], "order_id": web_ship.order_id,
                        "payment_date": web_ship.ship_date, "amount": web_ship.total, "method": "card"})
    pay["fee"] = (pay.amount * 0.029 + 0.30).round(2)
    bd = pd.offsets.BDay(2)
    pay["payout_date"] = pay.payment_date + bd

    returns_df = pd.DataFrame(returns, columns=["rma_id", "order_id", "line_no", "sku", "category", "qty_returned",
                                                "unit_price", "unit_cost", "refund_amount", "refund_tax",
                                                "return_date", "reason", "condition", "location"])
    rrng = np.random.default_rng(seed + 1)

    # ---------- chargebacks: most shipped fraud, plus a few disputes on real orders
    fr = oh[oh.is_fraud & oh.ship_date.notna()]
    fr = fr[rrng.random(len(fr)) < 0.85]
    legit = oh[(oh.channel == "web") & ~oh.is_fraud & oh.ship_date.notna()]
    legit = legit[rrng.random(len(legit)) < 0.0006]
    cb = pd.concat([fr.assign(reason="fraud"), legit.assign(reason="not received")])
    cb_df = pd.DataFrame({"chargeback_id": [f"CB-{n:05d}" for n in range(1, len(cb) + 1)],
                          "order_id": cb.order_id.values,
                          "chargeback_date": (cb.ship_date + pd.to_timedelta(rrng.integers(20, 60, len(cb)), unit="D")).values,
                          "amount": cb.total.values, "fee": 15.0, "reason": cb.reason.values})
    cb_df["status"] = np.where((cb_df.reason == "not received") & (rrng.random(len(cb_df)) < 0.6), "won", "lost")

    # ---------- wholesale invoices and payments
    wh = oh[(oh.channel == "wholesale") & oh.ship_date.notna()].copy()
    terms = {c.customer_id: c for c in WHOLESALE_CUSTOMERS}
    inv_rows = []
    for n, r in enumerate(wh.itertuples(index=False), 1):
        c = terms[r.customer_id]
        inv_date = r.ship_date.date()
        due = inv_date + timedelta(days=c.terms_days)
        p_disc, late_mu, late_sd = WHOLESALE_HABITS[r.customer_id]
        discount, paid = 0.0, None
        if r.customer_id == TROUBLED_SHOP and inv_date >= TROUBLE_START:
            late_mu, late_sd = 30 + (inv_date - TROUBLE_START).days / 8, 12
        if r.customer_id == TROUBLED_SHOP and inv_date >= STOP_PAYING - timedelta(days=60):
            paid = None                                         # never paid
        elif c.discount_pct and rrng.random() < p_disc:
            paid = inv_date + timedelta(days=int(rrng.integers(5, c.discount_days + 1)))
            discount = round(r.merchandise * float(c.discount_pct), 2)
        else:
            paid = due + timedelta(days=int(max(-5, rrng.normal(late_mu, late_sd))))
        if paid and paid > end:
            paid = None
        inv_rows.append({"invoice_id": f"INV-W{n:05d}", "order_id": r.order_id, "customer_id": r.customer_id,
                         "invoice_date": pd.Timestamp(inv_date), "due_date": pd.Timestamp(due),
                         "amount": r.total, "discount": discount,
                         "paid_date": pd.Timestamp(paid) if paid else pd.NaT,
                         "days_late": (paid - due).days if paid else np.nan})
    winv = pd.DataFrame(inv_rows)

    # ---------- customers, marketing, stock
    customers = pd.DataFrame({"customer_id": [f"CUS-{200001 + i}" for i in range(len(cust_state))],
                              "state": cust_state, "region": [REGION[s] for s in cust_state],
                              "first_order_date": pd.to_datetime(cust_first),
                              "acquisition_channel": cust_channel, "device": cust_device})
    first = customers.groupby([customers.first_order_date.dt.to_period("M"), "acquisition_channel"]).size()
    cac = {"search": 32, "social": 41, "email": 9, "referral": 18, "direct": 0}
    mk = first.rename("new_customers").reset_index()
    mk["month"] = mk.first_order_date.dt.to_timestamp()
    mk["spend"] = [round(n * cac[ch] * float(np.random.default_rng(seed + i).normal(1, 0.12)), 2)
                   for i, (n, ch) in enumerate(zip(mk.new_customers, mk.acquisition_channel))]
    marketing = mk[["month", "acquisition_channel", "spend", "new_customers"]].rename(
        columns={"acquisition_channel": "channel"})
    stock_weekly = pd.DataFrame(stock_rows, columns=["week", "sku", "location", "on_hand", "on_order"])
    products = pd.DataFrame([{"sku": p.sku, "style_id": p.style_id, "name": p.name, "category": p.category,
                              "size": p.size, "unit_cost": float(p.unit_cost), "list_price": float(p.list_price),
                              "weight_lb": float(p.weight_lb), "tax_code": p.tax_code, "season": p.season}
                             for p in prods])
    wholesale = pd.DataFrame([{"customer_id": c.customer_id, "name": c.name, "state": c.state,
                               "terms_days": c.terms_days, "credit_limit": float(c.credit_limit),
                               "discount_pct": float(c.discount_pct), "discount_days": c.discount_days}
                              for c in WHOLESALE_CUSTOMERS])

    tables = {
        "calendar": calendar, "weather": weather, "local_events": events, "products": products,
        "customers": customers, "wholesale_customers": wholesale,
        "order_header": oh, "order_line": ol, "shipments": shipments, "payments": pay,
        "returns": returns_df, "chargebacks": cb_df, "wholesale_invoices": winv,
        "purchase_receipts": rec, "opening_stock": opening_stock, "stock_weekly": stock_weekly,
        "web_funnel": pd.DataFrame(sessions_rows), "marketing": marketing,
    }
    return SimulationResult(tables, seed, start, end)


def backlog_need(q, order_state, i):
    """Units still waiting in a backorder queue (helper for the reorder rule)."""
    for oid, ln in q:
        st = order_state.get(oid)
        if st:
            yield st["waiting"].get((i, ln), 0)



def cached_simulation(path: str | Path = "pinecrest_sim.pkl", seed: int = 2023) -> SimulationResult:
    """Simulate once and keep the result in a file next to the chapter, so the
    next run (or the next chapter in the same folder) loads it in a second.
    Delete the file to simulate again."""
    import pickle
    path = Path(path)
    if path.exists():
        with path.open("rb") as f:
            sim = pickle.load(f)
        if sim.seed == seed:
            return sim
    sim = simulate_pinecrest(seed=seed)
    with path.open("wb") as f:
        pickle.dump(sim, f)
    return sim


# ====================================================================== into the general ledger
def build_ledger(sim: SimulationResult, cash: float = 900_000, equipment: float = 450_000):
    """A book 1 general ledger for Pinecrest with one summary entry per month
    for each kind of activity in the simulation.

    Real ERPs post every document; posting monthly totals keeps the ledger
    small while every balance still ties to the simulated tables.
    Returns the Ledger.
    """
    from erp_gl import JournalEntry, Ledger, money
    from .accounts import extend_chart

    t = sim.tables
    gl = Ledger(chart=extend_chart(pinecrest_chart()), company=COMPANY, business_unit=BUSINESS_UNIT)
    start = sim.start
    os_ = t["opening_stock"]
    stock_value = float((os_.qty * os_.unit_cost).sum())
    gl.post(JournalEntry(start, "Opening balances", source="GL", reference="OPEN")
            .debit("1000", cash).debit("1300", round(stock_value, 2)).debit("1500", equipment)
            .credit("3000", round(cash + equipment + stock_value, 2)))

    def month_end(p):
        return min((p.to_timestamp(how="end")).date(), sim.end)

    last_p = pd.Period(sim.end, freq="M")

    def post(p, desc, source, ref, lines):
        if p > last_p:
            return                                      # happens after the data ends
        je = JournalEntry(month_end(p), desc, source=source, reference=ref)
        for acct, dr, cr, dims in lines:
            if round(dr, 2) > 0:
                je.debit(acct, round(dr, 2), **dims)
            if round(cr, 2) > 0:
                je.credit(acct, round(cr, 2), **dims)
        if len(je.lines) >= 2:
            diff = je.total_debits - je.total_credits
            if diff:                                    # rounding of many rows: book it to bank fees
                if diff > 0:
                    je.credit("6500", diff)
                else:
                    je.debit("6500", -diff)
            gl.post(je)

    oh, ol, sh = t["order_header"], t["order_line"], t["shipments"]
    s = sh.merge(oh[["order_id", "channel", "merchandise", "shipping", "tax", "total", "customer_id"]], on="order_id")
    s["p"] = s.ship_date.dt.to_period("M")
    web, whs = s[s.channel == "web"], s[s.channel == "wholesale"]
    W, H = {"department": "D100"}, {"department": "D200"}
    for p, g in web.groupby("p"):
        post(p, f"Web sales shipped {p}", "AR", f"WEB-{p}", [
            ("1050", g.total.sum(), 0, {}), ("4000", 0, g.merchandise.sum(), W),
            ("4100", 0, g.shipping.sum(), W), ("2200", 0, g.tax.sum(), {})])
    for p, g in s.groupby("p"):
        post(p, f"Cost of goods shipped {p}", "OM", f"COGS-{p}", [
            ("5000", g.cogs.sum(), 0, {}), ("1300", 0, g.cogs.sum(), {})])
        post(p, f"Carrier charges {p}", "OM", f"FRT-{p}", [
            ("6620", g.carrier_cost.sum(), 0, {"department": "D300"}), ("2000", 0, g.carrier_cost.sum(), {})])
    pay = t["payments"].copy()
    pay["p"] = pay.payout_date.dt.to_period("M")
    for p, g in pay.groupby("p"):
        post(p, f"Card payouts {p}", "AR", f"PYO-{p}", [
            ("1000", g.amount.sum() - g.fee.sum(), 0, {}), ("6510", g.fee.sum(), 0, W),
            ("1050", 0, g.amount.sum(), {})])
    r = t["returns"].copy()
    r["p"] = r.return_date.dt.to_period("M")
    for p, g in r.groupby("p"):
        good, bad = g[g.condition == "resaleable"], g[g.condition == "damaged"]
        post(p, f"Customer returns and refunds {p}", "AR", f"RET-{p}", [
            ("4900", (g.refund_amount - g.refund_tax).sum(), 0, W), ("2200", g.refund_tax.sum(), 0, {}),
            ("1050", 0, g.refund_amount.sum(), {}),
            ("1300", good.unit_cost.sum(), 0, {}), ("5010", bad.unit_cost.sum(), 0, {}),
            ("5000", 0, g.unit_cost.sum(), {})])
        post(p, f"Refunds taken from payouts {p}", "AR", f"RFP-{p}", [
            ("1050", g.refund_amount.sum(), 0, {}), ("1000", 0, g.refund_amount.sum(), {})])
    cb = t["chargebacks"].copy()
    cb["p"] = cb.chargeback_date.dt.to_period("M")
    for p, g in cb.groupby("p"):
        lost = g[g.status == "lost"]
        post(p, f"Chargebacks {p}", "AR", f"CB-{p}", [
            ("6650", lost.amount.sum() + g.fee.sum(), 0, W), ("1000", 0, lost.amount.sum() + g.fee.sum(), {})])
    wi = t["wholesale_invoices"].copy()
    wi["p"] = wi.invoice_date.dt.to_period("M")
    for p, g in wi.groupby("p"):
        post(p, f"Wholesale invoices {p}", "AR", f"WINV-{p}", [
            ("1100", g.amount.sum(), 0, H), ("4010", 0, g.amount.sum(), H)])
    paid = wi[wi.paid_date.notna()].copy()
    paid["p"] = paid.paid_date.dt.to_period("M")
    for p, g in paid.groupby("p"):
        post(p, f"Wholesale payments {p}", "AR", f"WPAY-{p}", [
            ("1000", (g.amount - g.discount).sum(), 0, {}), ("4910", g.discount.sum(), 0, H),
            ("1100", 0, g.amount.sum(), H)])
    rec = t["purchase_receipts"]
    rec = rec[rec.receipt_date.notna()].copy()
    rec["value"] = rec.qty * rec.unit_cost
    rec["p"] = rec.receipt_date.dt.to_period("M")
    for p, g in rec.groupby("p"):
        post(p, f"Stock received from suppliers {p}", "IN", f"RCV-{p}", [
            ("1300", g.value.sum(), 0, {}), ("2010", 0, g.value.sum(), {})])
    # supplier invoices match the receipts (book 2 does this in detail); we pay them a month later,
    # and pay the carrier's monthly bill the month after it arrives
    months = pd.period_range(sim.start, sim.end, freq="M")
    rv = rec.groupby("p").value.sum()
    fr = s.groupby("p").carrier_cost.sum()
    for n, p in enumerate(months):
        if p in rv:
            post(p, f"Supplier invoices {p}", "AP", f"VCH-{p}", [("2010", rv[p], 0, {}), ("2000", 0, rv[p], {})])
        prev = months[n - 1] if n else None
        if prev is not None:
            due = rv.get(prev, 0) + fr.get(prev, 0)
            post(p, f"Supplier and carrier payments {p}", "AP", f"PAY-{p}", [("2000", due, 0, {}), ("1000", 0, due, {})])
    # running costs of the business
    orders_m = oh.groupby(oh.order_date.dt.to_period("M")).size()
    mk = t["marketing"].groupby(t["marketing"].month.dt.to_period("M")).spend.sum()
    for p in months:
        n_orders = int(orders_m.get(p, 0))
        payroll = 78_000 + 2.1 * n_orders
        other = 21_000 + 4_200 + mk.get(p, 0) + 5_000 + 8_500 + 0.65 * n_orders
        post(p, f"Running costs {p}", "GL", f"OPEX-{p}", [
            ("6000", payroll, 0, {"department": "D900"}), ("6100", 21_000, 0, {"department": "D300"}),
            ("6200", 4_200, 0, {"department": "D300"}), ("6300", mk.get(p, 0) + 5_000, 0, {"department": "D500"}),
            ("6600", 8_500, 0, {"department": "D900"}), ("6630", 0.65 * n_orders, 0, {"department": "D300"}),
            ("6400", 3_750, 0, {"department": "D900"}), ("1510", 0, 3_750, {}),
            ("1000", 0, payroll + other, {})])
    # sales tax: paid to the states in the month after each quarter
    tax_q = web.groupby(web.ship_date.dt.to_period("Q")).tax.sum() - \
        r.groupby(r.return_date.dt.to_period("Q")).refund_tax.sum().reindex(
            web.ship_date.dt.to_period("Q").unique(), fill_value=0)
    for q, amt in tax_q.items():
        p = (q + 1).asfreq("M", how="start")
        if p <= months[-1]:
            post(p, f"Sales tax paid for {q}", "AP", f"TAX-{q}", [("2200", amt, 0, {}), ("1000", 0, amt, {})])
    # bad debts: the shop that stopped paying is written off at year end, and we keep an allowance
    unpaid = wi[wi.paid_date.isna() & (wi.customer_id == TROUBLED_SHOP)]
    if len(unpaid):
        amt = float(unpaid.amount.sum())
        last = months[-1]
        post(last, "Allowance for doubtful accounts", "AR", "ALLOW", [("6640", amt, 0, {"department": "D900"}),
                                                                      ("1190", 0, amt, {})])
        post(last, f"Write-off {TROUBLED_SHOP}", "AR", "WO-1", [("1190", amt, 0, {}), ("1100", 0, amt, H)])
    return gl

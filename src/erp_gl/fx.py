"""Multiple currencies and business units.

Each business unit keeps its ledger in its own (functional) currency.
To report the whole group in one currency we translate each unit's
trial balance:

- assets and liabilities at the closing rate (the rate on the last day),
- revenue and expenses at the average rate of the period,
- owner capital at the historical rate (the rate when the money came in).

These three rates do not give a balanced result on their own. The
difference is booked to a special equity line called the
cumulative translation adjustment (CTA).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .ledger import Ledger


def sample_rates(start=date(2025, 1, 1), end=date(2025, 12, 31), seed=11) -> pd.DataFrame:
    """Daily exchange rates for 1 unit of foreign currency in USD.

    SAMPLE DATA: the rates start near real 2025 levels and then move as a
    random walk (small daily changes), which is how real exchange rates
    behave over short periods. They are not real market rates.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    start_level = {"CAD": 0.70, "MXN": 0.049, "EUR": 1.04}
    daily_vol = {"CAD": 0.003, "MXN": 0.006, "EUR": 0.004}
    frames = []
    for ccy, level in start_level.items():
        steps = rng.normal(0, daily_vol[ccy], len(days))
        rate = level * np.exp(np.cumsum(steps))
        frames.append(pd.DataFrame({"date": days, "currency": ccy, "usd_per_unit": rate.round(6)}))
    frames.append(pd.DataFrame({"date": days, "currency": "USD", "usd_per_unit": 1.0}))
    return pd.concat(frames, ignore_index=True)


def rate_on(rates: pd.DataFrame, currency: str, on: date) -> float:
    r = rates[(rates.currency == currency) & (rates.date <= pd.Timestamp(on))]
    return float(r.sort_values("date").usd_per_unit.iloc[-1])


def average_rate(rates: pd.DataFrame, currency: str, start: date, end: date) -> float:
    r = rates[(rates.currency == currency) & (rates.date >= pd.Timestamp(start))
              & (rates.date <= pd.Timestamp(end))]
    return float(r.usd_per_unit.mean())


def translate_trial_balance(gl: Ledger, rates: pd.DataFrame, start: date, end: date,
                            historical_rate: float | None = None) -> pd.DataFrame:
    """Translate one business unit's trial balance into USD."""
    tb = gl.trial_balance(as_of=end, exclude_sources=("CLOSE",))
    tb["net_local"] = tb.debit - tb.credit
    closing = rate_on(rates, gl.currency, end)
    average = average_rate(rates, gl.currency, start, end)
    historical = historical_rate if historical_rate is not None else rate_on(rates, gl.currency, start)

    def pick(t):
        if t in ("asset", "liability"):
            return closing, "closing"
        if t in ("revenue", "expense"):
            return average, "average"
        return historical, "historical"

    picked = tb.type.map(pick)
    tb["rate_type"] = [p[1] for p in picked]
    tb["rate"] = [p[0] for p in picked]
    tb["net_usd"] = (tb.net_local * tb.rate).round(2)
    cta = -round(tb.net_usd.sum(), 2)          # the amount that makes USD balance again
    cta_row = pd.DataFrame([{"account": "3900", "name": "Translation adjustment (CTA)",
                             "type": "equity", "debit": 0.0, "credit": 0.0,
                             "net_local": 0.0, "rate_type": "plug", "rate": np.nan,
                             "net_usd": cta}])
    out = pd.concat([tb, cta_row], ignore_index=True)
    out.insert(0, "business_unit", gl.business_unit)
    return out


def consolidate(translated: list[pd.DataFrame]) -> pd.DataFrame:
    """Add the translated trial balances of all units, account by account."""
    allb = pd.concat(translated, ignore_index=True)
    return (allb.groupby(["account", "name", "type"], as_index=False).net_usd.sum()
                .round({"net_usd": 2}))

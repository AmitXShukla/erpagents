"""Sample data for Riverbend Coffee Roasters.

IMPORTANT: everything in this file is made up. Riverbend Coffee
Roasters is not a real company. We generate the numbers with
numpy and Faker so they *look* like a real small business:
cafe sales are higher on weekends and in winter, payroll runs twice
a month, rent is paid on the 1st, and so on. Because we use a fixed
random seed, you get exactly the same numbers every time you run it,
and the numbers in the book match the numbers on your screen.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from .journal import JournalEntry
from .ledger import Ledger

DEPARTMENTS = pd.DataFrame([
    ("D100", "Roastery", "Production"),
    ("D200", "Cafes", "Retail"),
    ("D300", "Wholesale", "Sales"),
    ("D400", "Online Store", "Sales"),
    ("D900", "Head Office", "Admin"),
], columns=["department", "name", "group"])

LOCATIONS = pd.DataFrame([
    ("SEA", "Seattle", "West", "Roastery and flagship cafe"),
    ("PDX", "Portland", "West", "Cafe"),
    ("DEN", "Denver", "Mountain", "Cafe"),
    ("AUS", "Austin", "South", "Cafe"),
], columns=["location", "city", "region", "kind"])

CAFES = ["SEA", "PDX", "DEN", "AUS"]
CAFE_SIZE = {"SEA": 1.4, "PDX": 1.0, "DEN": 0.85, "AUS": 0.9}


def vendor_names(n=12, seed=7) -> list[str]:
    fake = Faker("en_US")
    Faker.seed(seed)
    return [fake.company() for _ in range(n)]


def _daily_cafe_sales(rng, day: date, loc: str) -> float:
    base = 2_000 * CAFE_SIZE[loc]
    weekend = 1.25 if day.weekday() >= 5 else 1.0
    # more coffee in winter, less in summer: a smooth yearly wave
    season = 1 + 0.12 * np.cos(2 * np.pi * (day.timetuple().tm_yday - 15) / 365)
    noise = rng.normal(1.0, 0.08)
    return round(base * weekend * season * noise, 2)


def build_sample_ledger(start=date(2025, 1, 1), months=12, seed=42) -> Ledger:
    """Create a ledger full of realistic looking (but fake) journal entries."""
    rng = np.random.default_rng(seed)
    vendors = vendor_names()
    gl = Ledger()

    # Opening entry: the owners put money in and the bank gives a loan.
    gl.post(JournalEntry(start, "Opening balances", source="GL", reference="OPEN-001")
            .debit("1000", 250_000).debit("1500", 180_000).debit("1210", 60_000)
            .credit("3000", 390_000).credit("2500", 100_000))

    end = (pd.Timestamp(start) + pd.DateOffset(months=months)).date()
    day = start
    inv_no = 1000
    while day < end:
        # 1. Cafe sales every day, one entry per cafe (cash in, sales tax owed)
        for loc in CAFES:
            gross = _daily_cafe_sales(rng, day, loc)
            tax = round(gross * 0.08, 2)
            gl.post(JournalEntry(day, f"Daily cafe sales {loc}", source="POS",
                                 reference=f"Z-{loc}-{day:%Y%m%d}")
                    .debit("1000", gross + tax, department="D200", location=loc)
                    .credit("4000", gross, department="D200", location=loc)
                    .credit("2200", tax, department="D200", location=loc))
            # cost of the coffee and milk that was sold, about 30% of sales
            cogs = round(gross * rng.normal(0.30, 0.015), 2)
            gl.post(JournalEntry(day, f"Cost of sales {loc}", source="INV")
                    .debit("5000", cogs, department="D200", location=loc)
                    .credit("1210", cogs, department="D100", location="SEA"))

        # 2. Wholesale invoices to grocery stores and offices, twice a week
        if day.weekday() in (1, 3):
            amt = round(rng.lognormal(np.log(3_000), 0.45), 2)
            inv_no += 1
            gl.post(JournalEntry(day, "Wholesale invoice", source="AR",
                                 reference=f"INV-{inv_no}")
                    .debit("1100", amt, department="D300", location="SEA")
                    .credit("4100", amt, department="D300", location="SEA"))
            cogs = round(amt * 0.45, 2)
            gl.post(JournalEntry(day, "Cost of wholesale", source="INV", reference=f"INV-{inv_no}")
                    .debit("5000", cogs, department="D300", location="SEA")
                    .credit("1210", cogs, department="D100", location="SEA"))
            # customers usually pay about 30 days later
            pay_day = day + timedelta(days=int(rng.integers(20, 45)))
            if pay_day < end:
                gl.post(JournalEntry(pay_day, "Customer payment", source="AR",
                                     reference=f"INV-{inv_no}")
                        .debit("1000", amt).credit("1100", amt))

        # 3. Online orders every day, smaller and growing over the year
        growth = 1 + 0.04 * ((day - start).days / 30)
        online = round(rng.gamma(4, 160) * growth, 2)
        gl.post(JournalEntry(day, "Online store orders", source="WEB")
                .debit("1000", online, department="D400", location="SEA")
                .credit("4200", online, department="D400", location="SEA"))

        # 4. Green coffee purchase from a farm importer every Monday
        if day.weekday() == 0:
            amt = round(rng.normal(22_500, 2_000), 2)
            vendor = vendors[int(rng.integers(0, 4))]
            gl.post(JournalEntry(day, f"Green coffee from {vendor}", source="AP",
                                 reference=f"PO-{day:%y%m%d}")
                    .debit("1200", amt, department="D100", location="SEA")
                    .credit("2000", amt))
            # roast it the same week: green inventory becomes roasted inventory
            gl.post(JournalEntry(day, "Roasting batch", source="INV")
                    .debit("1210", amt, department="D100", location="SEA")
                    .credit("1200", amt, department="D100", location="SEA"))
            # suppliers give us 14 days to pay
            pay_day = day + timedelta(days=14)
            if pay_day < end:
                gl.post(JournalEntry(pay_day, f"Pay {vendor}", source="AP",
                                     reference=f"PO-{day:%y%m%d}")
                        .debit("2000", amt).credit("1000", amt))

        # 5. Payroll on the 15th and the last day of the month
        month_end = (pd.Timestamp(day) + pd.offsets.MonthEnd(0)).date()
        if day.day == 15 or day == month_end:
            pay = JournalEntry(day, "Payroll", source="PAYROLL", reference=f"PR-{day:%Y%m%d}")
            total = 0.0
            for dept, base in [("D100", 9_500), ("D200", 24_000), ("D300", 5_500),
                               ("D400", 3_000), ("D900", 8_000)]:
                amt = round(base * rng.normal(1.0, 0.02), 2)
                total += amt
                pay.debit("6000", amt, department=dept)
            pay.credit("1010", round(total, 2))
            gl.post(pay)
            gl.post(JournalEntry(day, "Fund payroll bank", source="TREASURY")
                    .debit("1010", round(total, 2)).credit("1000", round(total, 2)))

        # 6. Monthly bills on the 1st: rent, utilities, software, marketing
        if day.day == 1:
            rent = JournalEntry(day, "Monthly rent", source="AP", reference=f"RENT-{day:%Y%m}")
            for loc, amt in [("SEA", 14_000), ("PDX", 7_500), ("DEN", 6_800), ("AUS", 7_200)]:
                rent.debit("6100", amt, department="D200" if loc != "SEA" else "D100", location=loc)
            rent.credit("1000", 35_500)
            gl.post(rent)
            util = round(rng.normal(4_200, 300) * (1.15 if day.month in (1, 2, 12, 7, 8) else 1), 2)
            gl.post(JournalEntry(day, "Utilities", source="AP")
                    .debit("6200", util, department="D100", location="SEA")
                    .credit("1000", util))
            gl.post(JournalEntry(day, "Software subscriptions", source="AP")
                    .debit("6600", 1_850, department="D900", location="SEA")
                    .credit("1000", 1_850))
            mkt = round(rng.uniform(2_000, 6_000), 2)
            gl.post(JournalEntry(day, "Marketing campaign", source="AP")
                    .debit("6300", mkt, department="D400", location="SEA")
                    .credit("1000", mkt))

        # 7. Month end: depreciation, loan interest, sales tax payment
        if day == month_end:
            gl.post(JournalEntry(day, "Monthly depreciation", source="ASSETS")
                    .debit("6400", 3_000, department="D100", location="SEA")
                    .credit("1510", 3_000, department="D100", location="SEA"))
            gl.post(JournalEntry(day, "Loan interest", source="TREASURY")
                    .debit("6500", round(100_000 * 0.07 / 12, 2))
                    .credit("1000", round(100_000 * 0.07 / 12, 2)))
            tax_due = gl.balance("2200", as_of=day)
            if tax_due > 0:
                gl.post(JournalEntry(day, "Pay sales tax", source="TAX")
                        .debit("2200", tax_due).credit("1000", tax_due))

        day += timedelta(days=1)

    return gl


def build_canada_ledger(start=date(2025, 1, 1), months=12, seed=43) -> Ledger:
    """A second business unit: Riverbend Coffee Canada, one cafe in Vancouver.

    SAMPLE DATA, kept in Canadian dollars (CAD). It opens in January 2025
    with money from the owners, sells coffee every day (busier on weekends
    and in winter), pays rent on the 1st and wages twice a month.
    """
    rng = np.random.default_rng(seed)
    gl = Ledger(company="Riverbend Coffee Canada", business_unit="CA01", currency="CAD")
    gl.post(JournalEntry(start, "Opening balances", source="GL", reference="OPEN-CA")
            .debit("1000", 150_000).debit("1500", 60_000).debit("1210", 15_000)
            .credit("3000", 225_000))
    end = (pd.Timestamp(start) + pd.DateOffset(months=months)).date()
    day = start
    while day < end:
        weekend = 1.3 if day.weekday() >= 5 else 1.0
        season = 1 + 0.15 * np.cos(2 * np.pi * (day.timetuple().tm_yday - 15) / 365)
        gross = round(2_600 * weekend * season * rng.normal(1, 0.08), 2)
        tax = round(gross * 0.05, 2)          # GST in British Columbia
        gl.post(JournalEntry(day, "Daily cafe sales YVR", source="POS")
                .debit("1000", gross + tax, department="D200", location="YVR")
                .credit("4000", gross, department="D200", location="YVR")
                .credit("2200", tax, department="D200", location="YVR"))
        cogs = round(gross * 0.31, 2)
        gl.post(JournalEntry(day, "Cost of sales YVR", source="INV")
                .debit("5000", cogs, department="D200", location="YVR")
                .credit("1210", cogs, department="D200", location="YVR"))
        if day.weekday() == 0:
            buy = round(rng.normal(6_000, 500), 2)
            gl.post(JournalEntry(day, "Roasted coffee from Seattle roastery", source="AP")
                    .debit("1210", buy, department="D200", location="YVR")
                    .credit("1000", buy))
        month_end = (pd.Timestamp(day) + pd.offsets.MonthEnd(0)).date()
        if day.day == 15 or day == month_end:
            wages = round(13_500 * rng.normal(1, 0.02), 2)
            gl.post(JournalEntry(day, "Payroll YVR", source="PAYROLL")
                    .debit("6000", wages, department="D200", location="YVR")
                    .credit("1000", wages))
        if day.day == 1:
            gl.post(JournalEntry(day, "Rent YVR", source="AP")
                    .debit("6100", 9_800, department="D200", location="YVR")
                    .credit("1000", 9_800))
        if day == month_end:
            gl.post(JournalEntry(day, "Depreciation YVR", source="ASSETS")
                    .debit("6400", 1_000, department="D200", location="YVR")
                    .credit("1510", 1_000, department="D200", location="YVR"))
            due = gl.balance("2200", as_of=day)
            if due > 0:
                gl.post(JournalEntry(day, "Pay GST", source="TAX")
                        .debit("2200", due).credit("1000", due))
        day += timedelta(days=1)
    return gl

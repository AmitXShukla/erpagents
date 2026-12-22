"""Sample data for Cedar Valley Health.

IMPORTANT: everything in this file is made up. Cedar Valley Health is
not a real hospital network, and the suppliers are not real companies.
We build the numbers with numpy so they *look* like the supply data of a
real hospital group from 2019 to 2022, including the COVID-19 waves:
masks and disinfectant usage jumps, elective surgery pauses, and panic
ordering of toilet paper in March 2020. With a fixed random seed you get
the same numbers every time, so the numbers in the book match your screen.

The UNSPSC codes and titles are real (from the public UNSPSC code list).
The GTIN barcode numbers use the 02 prefix, which GS1 keeps for internal
use inside one company, so they never match a real product.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from importlib import resources

import numpy as np
import pandas as pd

from erp_gl import Account, AccountType

from .documents import Supplier
from .items import Item, gtin_check_digit

COMPANY = "Cedar Valley Health"
BUSINESS_UNIT = "CVH01"

LOCATIONS = pd.DataFrame([
    ("FRE", "Cedar Valley Medical Center", "Fresno", "CA", "Hospital, 320 beds"),
    ("SAC", "North Ridge Hospital", "Sacramento", "CA", "Hospital, 180 beds"),
    ("BAK", "Kern Family Clinic", "Bakersfield", "CA", "Outpatient clinic"),
    ("MOD", "Stanislaus Clinic", "Modesto", "CA", "Outpatient clinic"),
    ("DC1", "Central Distribution Center", "Fresno", "CA", "Warehouse"),
], columns=["location", "name", "city", "state", "kind"])

DEPARTMENTS = pd.DataFrame([
    ("D110", "Emergency", "Clinical"),
    ("D120", "Surgery", "Clinical"),
    ("D130", "Intensive Care", "Clinical"),
    ("D140", "Inpatient Nursing", "Clinical"),
    ("D150", "Outpatient Clinics", "Clinical"),
    ("D210", "Pharmacy", "Clinical support"),
    ("D310", "Environmental Services", "Support"),
    ("D410", "Supply Chain", "Support"),
    ("D900", "Administration", "Support"),
], columns=["department", "name", "group"])


def cedar_valley_chart() -> dict[str, Account]:
    """The chart of accounts of Cedar Valley Health.

    It follows the same numbering as book 1 (1xxx assets, 2xxx
    liabilities, 3xxx equity, 4xxx revenue, 6xxx expenses) and uses the
    same Account class, so the general ledger from book 1 works as is.
    """
    A, L, E, R, X = (AccountType.ASSET, AccountType.LIABILITY, AccountType.EQUITY,
                     AccountType.REVENUE, AccountType.EXPENSE)
    rows = [
        ("1000", "Cash - Operating Bank", A),
        ("1010", "Cash - Payroll Bank", A),
        ("1100", "Patient Accounts Receivable", A),
        ("1220", "Inventory - Supplies", A),
        ("1230", "Inventory - Pharmacy", A),
        ("1300", "Prepaid Expenses", A),
        ("1500", "Medical Equipment", A),
        ("1510", "Accumulated Depreciation", A),
        ("2000", "Accounts Payable", L),
        ("2010", "GR/IR Clearing", L),
        ("2100", "Accrued Payroll", L),
        ("2500", "Bank Loan", L),
        ("3000", "Contributed Capital", E),
        ("3100", "Retained Earnings", E),
        ("4000", "Inpatient Revenue", R),
        ("4100", "Outpatient Revenue", R),
        ("4200", "Pharmacy Revenue", R),
        ("6000", "Salaries and Wages", X),
        ("6100", "Rent", X),
        ("6200", "Utilities", X),
        ("6400", "Depreciation Expense", X),
        ("6500", "Bank Fees and Interest", X),
        ("6600", "Office and Software", X),
        ("6700", "Purchased Services", X),
        ("6710", "Purchase Price Variance", X),
        ("6720", "Purchase Discounts Taken", X),
        ("6730", "Freight In", X),
        ("6740", "Sales and Use Tax on Purchases", X),
        ("6750", "Medical and Surgical Supplies Expense", X),
        ("6760", "Pharmaceuticals Expense", X),
        ("6770", "Housekeeping and Paper Supplies Expense", X),
    ]
    return {num: Account(num, name, typ) for num, name, typ in rows}


# ------------------------------------------------------------------ suppliers
SUPPLIERS = [
    Supplier("SUP-0101", "Sierra Paper and Janitorial", 30, city="Stockton", state="CA",
             tax_id="94-7710231"),
    Supplier("SUP-0102", "Valley Medical Distributors", 45, city="Fresno", state="CA",
             tax_id="77-1029384"),
    Supplier("SUP-0103", "Harborview Surgical Supply", 30, discount_pct=Decimal("0.02"), discount_days=10,
             city="Long Beach", state="CA", tax_id="95-3384721"),
    Supplier("SUP-0104", "Granite State Respiratory", 60, city="Manchester", state="NH",
             tax_id="02-6619045"),
    Supplier("SUP-0105", "Bluewater PPE Imports", 30, city="Oakland", state="CA",
             tax_id="88-4410276"),
    Supplier("SUP-0106", "Meridian Pharma Wholesale", 30, discount_pct=Decimal("0.01"), discount_days=15,
             city="Reno", state="NV", tax_id="88-0917735"),
    Supplier("SUP-0107", "Clearbrook Cleaning Products", 30, city="Portland", state="OR",
             tax_id="93-5520918"),
    Supplier("SUP-0108", "Tri-County Biomedical Equipment", 45, city="Phoenix", state="AZ",
             tax_id="86-2205561"),
]

# ------------------------------------------------------------------ items
# item_id, description, unspsc, uom, cost, category, essential, critical, stocked, supplier
_ITEM_ROWS = [
    ("ITM-10001", "Toilet tissue, 2-ply, 96 rolls", "14111704", "CS", 58.00, "Paper and Janitorial", True, False, True, "SUP-0101"),
    ("ITM-10002", "Paper towels, multifold, 16 packs", "14111703", "CS", 41.50, "Paper and Janitorial", True, False, True, "SUP-0101"),
    ("ITM-10003", "Facial tissues, 36 boxes", "14111701", "CS", 39.00, "Paper and Janitorial", False, False, True, "SUP-0101"),
    ("ITM-10004", "Trash bags, 40 gallon, 250 count", "47121701", "CS", 34.75, "Paper and Janitorial", True, False, True, "SUP-0107"),
    ("ITM-10005", "Hospital disinfectant, 1 gallon", "47131803", "EA", 18.20, "Cleaning and Disinfecting", True, False, True, "SUP-0107"),
    ("ITM-10006", "Bleach, germicidal, 1 gallon", "47131807", "EA", 7.90, "Cleaning and Disinfecting", True, False, True, "SUP-0107"),
    ("ITM-10007", "Disinfecting wipes, 160 count canister", "47131502", "EA", 9.40, "Cleaning and Disinfecting", True, False, True, "SUP-0107"),
    ("ITM-10008", "Hand sanitizer, 1 liter pump", "53131626", "EA", 12.60, "Cleaning and Disinfecting", True, False, True, "SUP-0107"),
    ("ITM-10009", "Liquid hand soap, 1 liter refill", "53131608", "EA", 6.30, "Cleaning and Disinfecting", True, False, True, "SUP-0107"),
    ("ITM-20001", "Exam gloves, nitrile, medium, 100", "42132203", "BX", 8.90, "PPE", True, False, True, "SUP-0105"),
    ("ITM-20002", "Exam gloves, nitrile, large, 100", "42132203", "BX", 8.90, "PPE", True, False, True, "SUP-0105"),
    ("ITM-20003", "Surgical gloves, sterile, size 7, 50 pairs", "42132205", "BX", 46.00, "PPE", True, False, True, "SUP-0103"),
    ("ITM-20004", "Surgical masks, ear loop, 50", "42131713", "BX", 6.50, "PPE", True, True, True, "SUP-0105"),
    ("ITM-20005", "N95 respirators, 20", "46182002", "BX", 24.00, "PPE", True, True, True, "SUP-0105"),
    ("ITM-20006", "Isolation gowns, level 2, 50", "42131612", "CS", 62.00, "PPE", True, True, True, "SUP-0105"),
    ("ITM-20007", "Surgical gowns, sterile, large, 20", "42131702", "CS", 88.00, "PPE", True, False, True, "SUP-0103"),
    ("ITM-20008", "Patient gowns, 50", "42131504", "CS", 71.00, "PPE", False, False, True, "SUP-0102"),
    ("ITM-30001", "Syringe 3 mL with needle, 100", "42142609", "BX", 19.80, "Medical-Surgical", True, False, True, "SUP-0102"),
    ("ITM-30002", "Syringe 10 mL without needle, 100", "42142608", "BX", 15.40, "Medical-Surgical", True, False, True, "SUP-0102"),
    ("ITM-30003", "IV administration set, 20", "42221609", "CS", 64.00, "Medical-Surgical", True, True, True, "SUP-0102"),
    ("ITM-30004", "IV bag, saline 1000 mL, 12", "42221701", "CS", 27.50, "Medical-Surgical", True, True, True, "SUP-0102"),
    ("ITM-30005", "Alcohol prep pads, 200", "42141503", "BX", 3.20, "Medical-Surgical", True, False, True, "SUP-0102"),
    ("ITM-30006", "Pulse oximeter sensors, adult, 24", "42181803", "BX", 96.00, "Medical-Surgical", True, False, True, "SUP-0103"),
    ("ITM-40001", "Oxygen masks, adult, 50", "42271708", "CS", 52.00, "Respiratory", True, True, True, "SUP-0104"),
    ("ITM-40002", "Ventilator HME filters, 50", "42272219", "CS", 118.00, "Respiratory", True, True, True, "SUP-0104"),
    ("ITM-50001", "Ventilator, intensive care", "42272205", "EA", 28500.00, "Equipment", True, True, False, "SUP-0108"),
    ("ITM-50002", "Ventilator, transport", "42272204", "EA", 11800.00, "Equipment", True, True, False, "SUP-0108"),
    ("ITM-50003", "Infusion pump, general use", "42222001", "EA", 3200.00, "Equipment", True, True, False, "SUP-0108"),
    ("ITM-50004", "Pulse oximeter, bedside", "42181801", "EA", 640.00, "Equipment", False, False, False, "SUP-0108"),
    ("ITM-50005", "Wheelchair, standard", "42192210", "EA", 310.00, "Equipment", False, False, False, "SUP-0102"),
    ("ITM-60001", "Acetaminophen 500 mg tablets, 1000", "51381701", "BT", 21.00, "Pharmacy", True, False, True, "SUP-0106"),
    ("ITM-60002", "Heparin 5000 units/mL vials, 25", "51131602", "BX", 74.00, "Pharmacy", True, True, True, "SUP-0106"),
    ("ITM-60003", "Dexamethasone 4 mg/mL vials, 25", "51422306", "BX", 33.00, "Pharmacy", True, True, True, "SUP-0106"),
]


# The expense account each category is charged to when it is used.
EXPENSE_ACCOUNT = {
    "Paper and Janitorial": "6770",
    "Cleaning and Disinfecting": "6770",
    "PPE": "6750",
    "Medical-Surgical": "6750",
    "Respiratory": "6750",
    "Pharmacy": "6760",
}


def sample_gtin(n: int) -> str:
    """A 14-digit GTIN with the 02 internal-use prefix and a correct check digit."""
    body = f"0200{n:09d}"
    return body + str(gtin_check_digit(body))


def item_master() -> list[Item]:
    items = []
    for i, (iid, desc, unspsc, uom, cost, cat, ess, crit, stocked, _sup) in enumerate(_ITEM_ROWS, 1):
        account = {"Equipment": "1500",          # equipment is an asset, not an expense
                   "Pharmacy": "1230"}.get(cat, "")   # medicines have their own inventory account
        items.append(Item(iid, desc, unspsc, uom, cost, sample_gtin(1000 + i), cat,
                          ess, crit, stocked, account, EXPENSE_ACCOUNT.get(cat, "")))
    return items


def preferred_supplier() -> dict[str, str]:
    """Which supplier we normally buy each item from."""
    return {row[0]: row[-1] for row in _ITEM_ROWS}


def items_frame() -> pd.DataFrame:
    sup = preferred_supplier()
    rows = [{"item_id": it.item_id, "description": it.description, "unspsc": it.unspsc,
             "uom": it.uom, "standard_cost": float(it.standard_cost), "gtin": it.gtin,
             "category": it.category, "essential": it.essential, "critical": it.critical,
             "stocked": it.stocked, "account": it.account,
             "expense_account": it.expense_account, "supplier_id": sup[it.item_id]} for it in item_master()]
    return pd.DataFrame(rows)


def suppliers_frame() -> pd.DataFrame:
    return pd.DataFrame([{"supplier_id": s.supplier_id, "name": s.name,
                          "terms_days": s.payment_terms_days,
                          "discount_pct": float(s.discount_pct), "discount_days": s.discount_days,
                          "city": s.city, "state": s.state, "tax_id": s.tax_id}
                         for s in SUPPLIERS])


def unspsc_codes() -> pd.DataFrame:
    """The real UNSPSC codes (with titles) that our items use, at all four levels."""
    path = resources.files("erp_p2p").joinpath("data/unspsc_subset.csv")
    with path.open(encoding="utf-8") as f:
        return pd.read_csv(f, dtype={"code": str})


# ------------------------------------------------------------------ pandemic demand
# Each wave is a bump in time: (peak week, width in weeks, strength 0..1).
COVID_WAVES = [
    (pd.Timestamp("2020-04-06"), 4.0, 1.00),   # first wave, spring 2020
    (pd.Timestamp("2020-07-20"), 3.0, 0.45),   # summer 2020
    (pd.Timestamp("2021-01-11"), 4.5, 0.85),   # winter 2020-21
    (pd.Timestamp("2021-09-06"), 3.5, 0.50),   # summer 2021
    (pd.Timestamp("2022-01-17"), 3.0, 0.70),   # winter 2021-22
]

PANIC_PEAK = pd.Timestamp("2020-03-16")   # the week shelves emptied in the US
PANIC_WIDTH = 2.0                          # weeks

# How much each category's real *usage* rises at the top of a full wave,
# and how much extra people *order* in panic (only strong in the first wave).
CATEGORY_SHOCK = {
    #  category                    usage  panic
    "Paper and Janitorial":       (0.15,  2.80),
    "Cleaning and Disinfecting":  (2.00,  2.50),
    "PPE":                        (3.50,  2.00),
    "Medical-Surgical":           (0.30,  0.80),
    "Respiratory":                (2.50,  1.50),
    "Equipment":                  (0.00,  6.00),
    "Pharmacy":                   (0.60,  0.90),
}


def wave_strength(weeks: pd.DatetimeIndex, first_wave_only=False) -> np.ndarray:
    """A number between 0 and 1 for each week: how strong COVID was then."""
    s = np.zeros(len(weeks))
    waves = COVID_WAVES[:1] if first_wave_only else COVID_WAVES
    for peak, width, height in waves:
        dist = (weeks - peak).days / 7.0
        s = np.maximum(s, height * np.exp(-0.5 * (dist / width) ** 2))
    return s


def weekly_usage_and_orders(item_id: str, base_per_week: float,
                            start="2019-01-07", end="2022-12-26", seed=11) -> pd.DataFrame:
    """Weekly units used and units ordered for one item.

    usage   = base * season * (1 + usage_shock * wave) * noise
    ordered = usage * (1 + panic * first_wave) * noise
    Panic buying came in a short, sharp burst in March 2020, before the
    first wave reached its peak, so it has its own narrow bump.
    """
    item = {it.item_id: it for it in item_master()}[item_id]
    usage_shock, panic = CATEGORY_SHOCK[item.category]
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, end, freq="W-MON")
    season = 1 + 0.06 * np.cos(2 * np.pi * (weeks.dayofyear - 15) / 365)   # a bit more in winter
    wave = wave_strength(weeks)
    panic_wave = np.exp(-0.5 * (((weeks - PANIC_PEAK).days / 7.0) / PANIC_WIDTH) ** 2)
    used = base_per_week * season * (1 + usage_shock * wave) * rng.normal(1, 0.05, len(weeks))
    ordered = used * (1 + panic * panic_wave) * rng.normal(1, 0.08, len(weeks))
    return pd.DataFrame({"week": weeks, "item_id": item_id,
                         "used": used.round().astype(int), "ordered": ordered.round().astype(int)})


def new_cedar_valley(opening_date: date = date(2020, 1, 1), cash=5_000_000,
                     equipment=12_000_000):
    """A fresh Cedar Valley Health: an empty ledger with an opening balance,
    and a procure to pay module with all suppliers and items loaded.

    Returns (gl, p2p). Chapters from part 2 on start with this, so they do
    not repeat the same set-up lines.
    """
    from erp_gl import JournalEntry, Ledger
    from .procurement import ProcureToPay

    gl = Ledger(chart=cedar_valley_chart(), company=COMPANY, business_unit=BUSINESS_UNIT)
    opening = (JournalEntry(opening_date, "Opening balances", source="GL", reference="OPEN")
               .debit("1000", cash).debit("1500", equipment)
               .credit("3000", cash + equipment))
    gl.post(opening)
    p2p = ProcureToPay(gl)
    for s in SUPPLIERS:
        p2p.add_supplier(s)
    for it in item_master():
        p2p.add_item(it)
    return gl, p2p

"""Four years of Cedar Valley Health supply data, 2019 to 2022.

IMPORTANT: everything here is made up. We simulate a hospital network
week by week so that the data *behaves* like real supply data:

- departments use supplies every week, a little more in winter;
- COVID-19 waves raise the use of masks, gowns and disinfectant;
- planned surgery stops for a few weeks in spring 2020;
- in March 2020 departments ask for far more than they use (panic);
- the distribution center (DC1) refills itself with an order-up-to
  policy, which passes the panic on to suppliers (the bullwhip effect);
- during the waves suppliers ship late and ship only part of an order;
- prices of protective equipment jump in 2020 and gloves again in 2021;
- invoices arrive late, some with wrong prices, a few twice;
- payments go out in a weekly payment run.

The result is a set of tables with the same columns as
erp_p2p.tables.to_frames(), plus true weekly usage and weekly stock.
post_to_ledger() then posts monthly summary entries into an erp_gl
Ledger, so the general ledger agrees with the documents.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from erp_gl import JournalEntry, Ledger

from .sample_data import (CATEGORY_SHOCK, EXPENSE_ACCOUNT, PANIC_PEAK, PANIC_WIDTH, SUPPLIERS,
                          items_frame, wave_strength)

# ------------------------------------------------------------------ the network
SITE_SCALE = {"FRE": 1.0, "SAC": 0.6, "BAK": 0.15, "MOD": 0.15}
SITE_DEPARTMENTS = {
    "FRE": ["D110", "D120", "D130", "D140", "D210", "D310"],
    "SAC": ["D110", "D120", "D130", "D140", "D210", "D310"],
    "BAK": ["D150", "D310"],
    "MOD": ["D150", "D310"],
}

# Normal units used per week across the whole network.
NETWORK_WEEKLY_USE = {
    "ITM-10001": 420, "ITM-10002": 300, "ITM-10003": 80, "ITM-10004": 150,
    "ITM-10005": 400, "ITM-10006": 120, "ITM-10007": 900, "ITM-10008": 900, "ITM-10009": 500,
    "ITM-20001": 1400, "ITM-20002": 1100, "ITM-20003": 120, "ITM-20004": 700, "ITM-20005": 300,
    "ITM-20006": 150, "ITM-20007": 60, "ITM-20008": 90,
    "ITM-30001": 400, "ITM-30002": 250, "ITM-30003": 120, "ITM-30004": 200, "ITM-30005": 300,
    "ITM-30006": 25, "ITM-40001": 80, "ITM-40002": 30,
    "ITM-60001": 40, "ITM-60002": 35, "ITM-60003": 40,
}

# Which departments use each item, with their share of the item's use.
CLINICAL = {"D110": 0.3, "D130": 0.25, "D140": 0.35, "D150": 0.1}
ITEM_DEPARTMENTS = {
    "Paper and Janitorial": {"D310": 1.0},
    "Cleaning and Disinfecting": {"D310": 0.6, "D110": 0.15, "D130": 0.1, "D140": 0.1, "D150": 0.05},
    "PPE": CLINICAL,
    "Medical-Surgical": CLINICAL,
    "Respiratory": {"D130": 0.7, "D110": 0.3},
    "Pharmacy": {"D210": 1.0},
}
SURGERY_ITEMS = {"ITM-20003": {"D120": 1.0}, "ITM-20007": {"D120": 1.0}}

# How each supplier behaves in a crisis: normal lead time in days, how much
# longer it gets at the top of a wave, and the share it can ship at worst.
@dataclass(frozen=True)
class SupplierProfile:
    lead_days: float
    lead_mult: float
    worst_fill: float


SUPPLIER_PROFILE = {
    "SUP-0101": SupplierProfile(4, 1.5, 0.60),   # Sierra Paper and Janitorial
    "SUP-0102": SupplierProfile(3, 1.3, 0.90),   # Valley Medical Distributors
    "SUP-0103": SupplierProfile(5, 1.6, 0.80),   # Harborview Surgical Supply
    "SUP-0104": SupplierProfile(7, 3.0, 0.45),   # Granite State Respiratory
    "SUP-0105": SupplierProfile(12, 4.0, 0.30),  # Bluewater PPE Imports (overseas)
    "SUP-0106": SupplierProfile(3, 1.4, 0.80),   # Meridian Pharma Wholesale
    "SUP-0107": SupplierProfile(5, 2.5, 0.40),   # Clearbrook Cleaning Products
    "SUP-0108": SupplierProfile(21, 3.0, 0.40),  # Tri-County Biomedical Equipment
}

# Capital equipment bought by requisition, units per quarter in a normal year.
EQUIPMENT_PER_QUARTER = {"ITM-50001": 1, "ITM-50002": 1, "ITM-50003": 4,
                         "ITM-50004": 8, "ITM-50005": 5}
EQUIPMENT_DEPARTMENT = {"ITM-50001": "D130", "ITM-50002": "D110", "ITM-50003": "D140",
                        "ITM-50004": "D110", "ITM-50005": "D140"}

ELECTIVE_PAUSE = (pd.Timestamp("2020-03-23"), pd.Timestamp("2020-05-10"))
DEXAMETHASONE_FROM = pd.Timestamp("2020-06-16")   # the week a large trial reported its benefit
VACCINE_SYRINGES = (pd.Timestamp("2021-01-04"), pd.Timestamp("2021-06-28"))
SHIPPING_CRISIS = (pd.Timestamp("2021-08-01"), pd.Timestamp("2022-03-31"))


def _bump(weeks: pd.DatetimeIndex, start, end) -> np.ndarray:
    return ((weeks >= start) & (weeks <= end)).astype(float)


def price_index(category: str, item_id: str, weeks: pd.DatetimeIndex) -> np.ndarray:
    """How far each week's price is above the normal (standard) price."""
    first = wave_strength(weeks, first_wave_only=True)
    later = np.clip(wave_strength(weeks) - first, 0, None)
    # prices stay high for months after the first wave: a slow decay
    slow = pd.Series(first).ewm(halflife=12).mean().to_numpy()
    lift = {"PPE": 2.5, "Cleaning and Disinfecting": 0.5, "Respiratory": 0.4,
            "Equipment": 0.25, "Paper and Janitorial": 0.08,
            "Medical-Surgical": 0.1, "Pharmacy": 0.05}[category]
    idx = 1 + lift * slow + 0.2 * lift * later
    if item_id in ("ITM-20001", "ITM-20002"):                # the 2021 glove shortage
        idx += 0.9 * _bump(weeks, pd.Timestamp("2021-01-01"), pd.Timestamp("2021-09-30"))
    if item_id == "ITM-60003":
        idx += 0.4 * _bump(weeks, DEXAMETHASONE_FROM, pd.Timestamp("2020-12-31"))
    inflation = 1 + 0.06 * np.clip((weeks - pd.Timestamp("2022-01-01")).days / 365, 0, 1)
    return idx * inflation


@dataclass
class SimulationResult:
    tables: dict[str, pd.DataFrame]

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    def keys(self):
        return self.tables.keys()

    def save_csv(self, folder: str | Path) -> list[Path]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, df in self.tables.items():
            p = folder / f"{name}.csv"
            df.to_csv(p, index=False)
            paths.append(p)
        return paths


def load_csv(folder: str | Path) -> SimulationResult:
    folder = Path(folder)
    tables = {}
    for p in sorted(folder.glob("*.csv")):
        df = pd.read_csv(p, dtype={"unspsc": str, "gtin": str, "account": str,
                                   "expense_account": str})
        for c in df.columns:
            if c.endswith("_date") or c in ("week", "due_date", "need_by"):
                df[c] = pd.to_datetime(df[c])
        tables[p.stem] = df
    return SimulationResult(tables)


def simulate_cedar_valley(start="2019-01-07", end="2022-12-26", seed=2020) -> SimulationResult:
    """Run the whole network week by week and return all the tables."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, end, freq="W-MON")
    items = items_frame().set_index("item_id")
    suppliers = {s.supplier_id: s for s in SUPPLIERS}
    stocked = [i for i in NETWORK_WEEKLY_USE]                       # all stocked items
    n_weeks = len(weeks)
    season = 1 + 0.06 * np.cos(2 * np.pi * (weeks.dayofyear - 15) / 365)
    wave = wave_strength(weeks)
    panic = np.exp(-0.5 * (((weeks - PANIC_PEAK).days / 7.0) / PANIC_WIDTH) ** 2)
    pause = _bump(weeks, *ELECTIVE_PAUSE)

    # ---------------------------------------------------------- 1. true usage and requests
    usage_rows, msr_h, msr_l = [], [], []
    request = {i: np.zeros(n_weeks) for i in stocked}               # network requests per week
    req_detail = []                                                 # (week_idx, msr_id, line, item, qty)
    msr_no = 400000
    for site, depts in SITE_DEPARTMENTS.items():
        for dept in depts:
            dept_lines = []
            for item_id in stocked:
                cat = items.loc[item_id, "category"]
                share = (SURGERY_ITEMS.get(item_id) or ITEM_DEPARTMENTS[cat]).get(dept, 0.0)
                if share == 0:
                    continue
                base = NETWORK_WEEKLY_USE[item_id] / sum(SITE_SCALE.values()) * SITE_SCALE[site]
                if dept == "D150" and site in ("BAK", "MOD"):
                    base *= 4.0          # clinics carry the outpatient share on their own
                use_shock, panic_mult = CATEGORY_SHOCK[cat]
                shock = use_shock * wave
                if item_id == "ITM-60003":
                    shock = 3.0 * wave * (weeks >= DEXAMETHASONE_FROM)
                if item_id in ("ITM-30001", "ITM-30002"):
                    shock = shock + 0.8 * _bump(weeks, *VACCINE_SYRINGES) * (dept == "D150")
                mult = 1 - 0.6 * pause if dept == "D120" else 1.0
                used = base * share * season * (1 + shock) * mult * rng.normal(1, 0.06, n_weeks)
                used = np.clip(used, 0, None).round()
                asked = used * (1 + panic_mult * panic) * rng.normal(1, 0.08, n_weeks)
                asked = np.clip(asked, 0, None).round()
                for w in range(n_weeks):
                    if used[w] > 0:
                        usage_rows.append((weeks[w], site, dept, item_id, int(used[w])))
                dept_lines.append((item_id, asked))
            for w in range(n_weeks):
                lines = [(i, int(q[w])) for i, q in dept_lines if q[w] > 0]
                if not lines:
                    continue
                msr_no += 1
                mid = f"MSR-{msr_no}"
                d = weeks[w] + pd.Timedelta(days=int(rng.integers(0, 3)))
                msr_h.append({"msr_id": mid, "msr_date": d, "department": dept,
                              "from_location": "DC1", "to_location": site,
                              "requester": f"{dept}-{site}"})
                for n, (i, q) in enumerate(lines, 1):
                    msr_l.append({"msr_id": mid, "line_no": n, "item_id": i, "qty": float(q)})
                    request[i][w] += q
                    req_detail.append((w, mid, n, i, q))

    # ---------------------------------------------------------- 2. DC1 replenishment
    stock_rows, po_h, po_l, rc_h, rc_l, auto_req_h, auto_req_l = [], [], [], [], [], [], []
    issued = {}                                                     # (msr_id, line) -> qty issued
    po_no, rcv_no, req_no = 100000, 500000, 30000
    on_hand = {i: NETWORK_WEEKLY_USE[i] * 3.0 for i in stocked}     # start with 3 weeks of stock
    value = {i: on_hand[i] * float(items.loc[i, "standard_cost"]) for i in stocked}
    opening = pd.DataFrame({"item_id": stocked, "qty": [on_hand[i] for i in stocked],
                            "value": [round(value[i], 2) for i in stocked],
                            "as_of": weeks[0] - pd.Timedelta(days=1)})
    recent_lead = {sid: [] for sid in SUPPLIER_PROFILE}   # planners learn from the last receipts
    pipeline = []        # pending deliveries: (arrival_week_idx, arrival_date, po_id, line, item, qty, price)
    details_by_week = {}
    for rec in req_detail:
        details_by_week.setdefault(rec[0], []).append(rec)
    prices = {i: float(items.loc[i, "standard_cost"])
              * price_index(items.loc[i, "category"], i, weeks) for i in items.index}
    supplier_of = items["supplier_id"].to_dict()
    po_dates = {}

    def disruption(sid, w):
        prof = SUPPLIER_PROFILE[sid]
        lead = prof.lead_days * (1 + (prof.lead_mult - 1) * wave[w])
        fill = 1 - (1 - prof.worst_fill) * min(1.0, wave[w] * 1.15)
        if sid == "SUP-0105" and SHIPPING_CRISIS[0] <= weeks[w] <= SHIPPING_CRISIS[1]:
            lead *= 1.4
        if sid in ("SUP-0101", "SUP-0107"):                   # paper and cleaning panic
            fill = min(fill, 1 - 0.5 * panic[w])
        return lead, max(0.05, fill)

    for w in range(n_weeks):
        # deliveries that arrive this week
        arrived = [p for p in pipeline if p[0] == w]
        pipeline = [p for p in pipeline if p[0] != w]
        by_receipt = {}
        for _, adate, po_id, line, item_id, qty, price in arrived:
            by_receipt.setdefault((po_id, adate), []).append((line, item_id, qty, price))
        for (po_id, adate), lines in sorted(by_receipt.items(), key=lambda x: x[0][1]):
            rcv_no += 1
            rid = f"RCV-{rcv_no}"
            rc_h.append({"receipt_id": rid, "receipt_date": adate, "po_id": po_id,
                         "location": "DC1"})
            sid_r = supplier_of[lines[0][1]]
            recent_lead[sid_r] = (recent_lead[sid_r] + [(adate - po_dates[po_id]).days])[-10:]
            for n, (line, item_id, qty, price) in enumerate(lines, 1):
                rejected = int(qty * 0.02) if rng.random() < 0.03 else 0     # damaged cartons
                good = qty - rejected
                rc_l.append({"receipt_id": rid, "line_no": n, "po_id": po_id, "po_line": line,
                             "item_id": item_id, "qty": float(good),
                             "qty_rejected": float(rejected), "value": round(good * price, 2)})
                on_hand[item_id] += good
                value[item_id] += good * price
        # issue this week's requests from stock, in order; short lines are partly filled
        issued_week = {}
        for _, mid, n, item_id, q in details_by_week.get(w, []):
            give = min(q, on_hand[item_id])
            issued_week[item_id] = issued_week.get(item_id, 0) + give
            avg = value[item_id] / on_hand[item_id] if on_hand[item_id] > 0 else 0.0
            issued[(mid, n)] = (give, round(give * avg, 2))
            on_hand[item_id] -= give
            value[item_id] -= give * avg
        # review stock and order up to target
        for item_id in stocked:
            sid = supplier_of[item_id]
            hist = request[item_id][max(0, w - 7): w + 1]
            forecast = hist.mean() if len(hist) else NETWORK_WEEKLY_USE[item_id]
            sigma = hist.std() if len(hist) > 2 else 0.2 * forecast
            known = recent_lead[sid]
            plan_lead_weeks = (np.mean(known) if known else SUPPLIER_PROFILE[sid].lead_days) / 7
            target = forecast * (plan_lead_weeks + 1) + 1.65 * sigma * np.sqrt(plan_lead_weeks + 1)
            on_order = sum(p[5] for p in pipeline if p[4] == item_id)
            position = on_hand[item_id] + on_order
            qty = int(np.ceil(max(0.0, target - position)))
            stock_rows.append({"week": weeks[w], "item_id": item_id,
                               "on_hand": round(on_hand[item_id]), "on_order": round(on_order),
                               "requested": int(request[item_id][w]),
                               "issued": int(issued_week.get(item_id, 0)),
                               "value": round(value[item_id], 2)})
            if qty <= 0:
                continue
            req_no += 1
            po_no += 1
            req_id, po_id = f"REQ-{req_no}", f"PO-{po_no}"
            po_date = weeks[w] + pd.Timedelta(days=1)
            po_dates[po_id] = po_date
            price = round(prices[item_id][w], 2)
            auto_req_h.append({"req_id": req_id, "req_date": weeks[w], "requester": "AUTO_REPL",
                               "department": "D410", "location": "DC1", "status": "ordered",
                               "approved_by": "AUTO_REPL"})
            auto_req_l.append({"req_id": req_id, "line_no": 1, "item_id": item_id,
                               "qty": float(qty), "need_by": po_date + pd.Timedelta(days=7)})
            po_h.append({"po_id": po_id, "po_date": po_date, "supplier_id": sid, "req_id": req_id,
                         "buyer": "buyer-dc", "status": "open", "revision": 0})
            account = items.loc[item_id, "account"] or "1220"
            po_l.append({"po_id": po_id, "line_no": 1, "item_id": item_id, "qty": float(qty),
                         "unit_price": price, "amount": round(qty * price, 2), "account": account,
                         "department": "D410", "location": "DC1"})
            lead, fill = disruption(sid, w)
            first_qty = int(round(qty * fill))
            days = max(1, int(round(lead * rng.lognormal(0, 0.25))))
            arrive = po_date + pd.Timedelta(days=days)
            if first_qty > 0:
                aw = int(np.searchsorted(weeks, arrive, side="right") - 1)
                if aw < n_weeks:
                    pipeline.append((max(aw, w + 1), arrive, po_id, 1, item_id, first_qty, price))
            rest = qty - first_qty
            if rest > 0 and rng.random() < 0.7:                    # the rest comes later
                arrive2 = arrive + pd.Timedelta(days=int(days * rng.uniform(1, 2)))
                aw2 = int(np.searchsorted(weeks, arrive2, side="right") - 1)
                if aw2 < n_weeks:
                    pipeline.append((max(aw2, w + 1), arrive2, po_id, 1, item_id, rest, price))

    # ---------------------------------------------------------- 3. equipment requisitions
    req_h, req_l = list(auto_req_h), list(auto_req_l)
    for q_start in pd.date_range(start, end, freq="QS"):
        qw = min(int(np.searchsorted(weeks, q_start)), n_weeks - 1)
        for item_id, per_q in EQUIPMENT_PER_QUARTER.items():
            surge = 1 + 6 * wave[qw: qw + 13].max() if item_id in ("ITM-50001", "ITM-50002",
                                                                   "ITM-50003") else 1
            n = int(rng.poisson(per_q * surge))
            if n == 0:
                continue
            site = rng.choice(["FRE", "SAC"], p=[0.65, 0.35])
            dept = EQUIPMENT_DEPARTMENT[item_id]
            req_no += 1
            po_no += 1
            rd = q_start + pd.Timedelta(days=int(rng.integers(0, 60)))
            if rd > weeks[-1]:
                continue
            w = int(np.searchsorted(weeks, rd, side="right") - 1)
            req_id, po_id = f"REQ-{req_no}", f"PO-{po_no}"
            price = round(prices[item_id][w], 2)
            approver = "cfo" if n * price > 50000 else ("director" if n * price > 5000 else "manager")
            req_h.append({"req_id": req_id, "req_date": rd, "requester": f"{dept}-{site}",
                          "department": dept, "location": site, "status": "ordered",
                          "approved_by": approver})
            req_l.append({"req_id": req_id, "line_no": 1, "item_id": item_id, "qty": float(n),
                          "need_by": rd + pd.Timedelta(days=30)})
            po_date = rd + pd.Timedelta(days=int(rng.integers(1, 6)))
            po_h.append({"po_id": po_id, "po_date": po_date, "supplier_id": supplier_of[item_id],
                         "req_id": req_id, "buyer": "buyer-capital", "status": "open",
                         "revision": 0})
            po_l.append({"po_id": po_id, "line_no": 1, "item_id": item_id, "qty": float(n),
                         "unit_price": price, "amount": round(n * price, 2),
                         "account": items.loc[item_id, "account"] or "1500",
                         "department": dept, "location": site})
            lead, _ = disruption(supplier_of[item_id], w)
            arrive = po_date + pd.Timedelta(days=max(3, int(round(lead * rng.lognormal(0, 0.3)))))
            if arrive <= weeks[-1] + pd.Timedelta(days=6):
                rcv_no += 1
                rid = f"RCV-{rcv_no}"
                rc_h.append({"receipt_id": rid, "receipt_date": arrive, "po_id": po_id,
                             "location": site})
                rc_l.append({"receipt_id": rid, "line_no": 1, "po_id": po_id, "po_line": 1,
                             "item_id": item_id, "qty": float(n), "qty_rejected": 0.0,
                             "value": round(n * price, 2)})

    # ---------------------------------------------------------- 4. invoices and payments
    po_h_df = pd.DataFrame(po_h)
    po_l_df = pd.DataFrame(po_l)
    rc_h_df = pd.DataFrame(rc_h)
    rc_l_df = pd.DataFrame(rc_l)
    price_of = po_l_df.set_index(["po_id", "line_no"]).unit_price.to_dict()
    supplier_of_po = po_h_df.set_index("po_id").supplier_id.to_dict()
    lines_of = {k: g for k, g in rc_l_df.groupby("receipt_id")}
    vc_h, vc_l, pay = [], [], []
    vch_no, inv_counter = 200000, {sid: 1000 for sid in suppliers}
    for r in rc_h_df.merge(rc_l_df.groupby("receipt_id").agg(merch=("value", "sum")),
                           left_on="receipt_id", right_index=True).itertuples():
        if rng.random() < 0.02:          # a few receipts are never billed (yet)
            continue
        sid = supplier_of_po[r.po_id]
        s = suppliers[sid]
        lines = lines_of[r.receipt_id]
        early = rng.random() < 0.03
        inv_date = r.receipt_date + pd.Timedelta(days=int(-rng.integers(1, 6) if early
                                                          else rng.integers(0, 15)))
        inv_counter[sid] += 1
        inv_no = f"{sid[-2:]}-{inv_counter[sid]}"
        vch_no += 1
        vid = f"VCH-{vch_no}"
        merch, variance_flag = 0.0, False
        line_rows = []
        for ln in lines.itertuples():
            p = price_of[(ln.po_id, ln.po_line)]
            if rng.random() < 0.06:
                p = round(p * (1 + rng.uniform(0.005, 0.08)), 2)
                variance_flag = True
            amt = round(ln.qty * p, 2)
            merch += amt
            line_rows.append({"voucher_id": vid, "line_no": ln.line_no, "po_line": ln.po_line,
                              "qty": ln.qty, "unit_price": p, "amount": amt})
        freight = round(merch * 0.01, 2) if rng.random() < 0.15 else 0.0
        total = round(merch + freight, 2)
        po_value = float(lines.value.sum())
        exception = variance_flag and abs(merch - po_value) > max(5.0, 0.02 * po_value)
        terms = pd.Timedelta(days=s.payment_terms_days)
        post_date = inv_date + pd.Timedelta(days=int(rng.integers(5, 15))) if exception else inv_date
        post_date = max(post_date, r.receipt_date)
        vc_h.append({"voucher_id": vid, "invoice_no": inv_no, "invoice_date": inv_date,
                     "supplier_id": sid, "po_id": r.po_id, "receipt_id": r.receipt_id,
                     "merchandise": round(merch, 2), "freight": freight, "tax": 0.0,
                     "total": total, "due_date": inv_date + terms, "posted_date": post_date,
                     "match_exception": bool(exception), "is_duplicate": False})
        vc_l.extend(line_rows)
        if rng.random() < 0.012:         # the same bill sent twice, number typed a bit differently
            vch_no += 1
            twin = dict(vc_h[-1])
            twin.update({"voucher_id": f"VCH-{vch_no}",
                         "invoice_no": rng.choice([inv_no.replace("-", ""), inv_no + "A",
                                                   inv_no.lower(), " " + inv_no]),
                         "invoice_date": inv_date + pd.Timedelta(days=int(rng.integers(0, 20))),
                         "is_duplicate": True})
            twin["due_date"] = twin["invoice_date"] + terms
            twin["posted_date"] = max(twin["invoice_date"], r.receipt_date)
            vc_h.append(twin)
            vc_l.extend([{**lr, "voucher_id": twin["voucher_id"]} for lr in line_rows])

    vc_h_df = pd.DataFrame(vc_h)
    # weekly payment run on Fridays: pay what is due within a week, or inside a discount window
    fridays = pd.date_range(weeks[0] + pd.Timedelta(days=4), weeks[-1] + pd.Timedelta(days=4),
                            freq="W-FRI")
    pay_date = []
    for v in vc_h_df.itertuples():
        s = suppliers[v.supplier_id]
        disc_until = (v.invoice_date + pd.Timedelta(days=s.discount_days)
                      if s.discount_days else None)
        target = v.due_date - pd.Timedelta(days=6)
        if disc_until is not None:
            target = min(target, disc_until - pd.Timedelta(days=4))
        target = max(target, v.posted_date)
        i = int(np.searchsorted(fridays, target))
        pay_date.append(fridays[i] if i < len(fridays) else pd.NaT)
    vc_h_df["paid_date"] = pay_date
    pay_no = 700000
    for v in vc_h_df.itertuples():
        if pd.isna(v.paid_date):
            continue
        s = suppliers[v.supplier_id]
        disc = 0.0
        if s.discount_days and v.paid_date <= v.invoice_date + pd.Timedelta(days=s.discount_days):
            disc = round(v.total * float(s.discount_pct), 2)
        pay_no += 1
        pay.append({"payment_id": f"PAY-{pay_no}", "payment_date": v.paid_date,
                    "voucher_id": v.voucher_id, "supplier_id": v.supplier_id,
                    "amount": round(v.total - disc, 2), "discount": disc,
                    "method": "WIRE" if v.total > 100000 else "ACH"})
    vc_h_df["status"] = np.where(vc_h_df.paid_date.notna(), "paid", "posted")

    # ---------------------------------------------------------- 5. assemble the tables
    msr_l_df = pd.DataFrame(msr_l)
    iss = pd.DataFrame([(m, n, q, v) for (m, n), (q, v) in issued.items()],
                       columns=["msr_id", "line_no", "qty_issued", "issued_value"])
    msr_l_df = msr_l_df.merge(iss, on=["msr_id", "line_no"], how="left").fillna(
        {"qty_issued": 0.0, "issued_value": 0.0})
    msr_h_df = pd.DataFrame(msr_h)
    short = msr_l_df.groupby("msr_id").apply(lambda g: (g.qty_issued < g.qty).any(),
                                             include_groups=False)
    msr_h_df["status"] = msr_h_df.msr_id.map(lambda m: "backordered" if short.get(m) else "issued")

    received = rc_l_df.groupby(["po_id", "po_line"]).qty.sum()
    invoiced = (pd.DataFrame(vc_l).merge(vc_h_df[["voucher_id", "po_id", "is_duplicate"]],
                                         on="voucher_id")
                .query("~is_duplicate").groupby(["po_id", "po_line"]).qty.sum())
    po_l_df["qty_received"] = [float(received.get((p, l), 0.0))
                               for p, l in zip(po_l_df.po_id, po_l_df.line_no)]
    po_l_df["qty_invoiced"] = [float(invoiced.get((p, l), 0.0))
                               for p, l in zip(po_l_df.po_id, po_l_df.line_no)]
    status = np.where(po_l_df.qty_received >= po_l_df.qty, "received",
                      np.where(po_l_df.qty_received > 0, "partially_received", "open"))
    old = po_h_df.po_date < weeks[-1] - pd.Timedelta(days=90)
    po_h_df["status"] = pd.Series(status).where(~(old & (status != "received")), "closed").values
    po_h_df["total"] = po_l_df.groupby("po_id").amount.sum().reindex(po_h_df.po_id).values

    usage = pd.DataFrame(usage_rows, columns=["week", "location", "department", "item_id", "used"])
    tables = {
        "items": items.reset_index(),
        "suppliers": pd.DataFrame([{"supplier_id": s.supplier_id, "name": s.name,
                                    "terms_days": s.payment_terms_days,
                                    "discount_pct": float(s.discount_pct),
                                    "discount_days": s.discount_days, "city": s.city,
                                    "state": s.state, "tax_id": s.tax_id} for s in SUPPLIERS]),
        "usage": usage,
        "opening_stock": opening,
        "stock_weekly": pd.DataFrame(stock_rows),
        "msr_header": msr_h_df, "msr_line": msr_l_df,
        "requisition_header": pd.DataFrame(req_h), "requisition_line": pd.DataFrame(req_l),
        "po_header": po_h_df, "po_line": po_l_df,
        "receipt_header": rc_h_df, "receipt_line": rc_l_df,
        "voucher_header": vc_h_df, "voucher_line": pd.DataFrame(vc_l),
        "payment": pd.DataFrame(pay),
    }
    return SimulationResult(tables)


# ------------------------------------------------------------------ posting to the ledger
def post_to_ledger(sim: SimulationResult, gl: Ledger, with_hospital=True, seed=7) -> Ledger:
    """Post one summary journal entry per month and source into the ledger:
    receipts (PO), invoices and payments (AP), issues (IN), and, if asked,
    the hospital's own revenue, payroll, rent and utilities (GL).
    Duplicate invoices are left out: we assume AP caught them in time."""
    t = sim.tables
    items = t["items"].set_index("item_id")
    month = lambda s: s.dt.to_period("M")

    rc = t["receipt_line"].merge(t["receipt_header"][["receipt_id", "receipt_date"]], on="receipt_id")
    rc = rc.merge(t["po_line"][["po_id", "line_no", "account", "department", "location"]],
                  left_on=["po_id", "po_line"], right_on=["po_id", "line_no"],
                  suffixes=("", "_po"))
    vh = t["voucher_header"].query("~is_duplicate")
    vl = t["voucher_line"].merge(vh[["voucher_id", "po_id", "posted_date"]], on="voucher_id")
    vl = vl.merge(t["po_line"][["po_id", "line_no", "unit_price"]], left_on=["po_id", "po_line"],
                  right_on=["po_id", "line_no"], suffixes=("", "_po"))
    vl["at_po"] = (vl.qty * vl.unit_price_po).round(2)
    vl["ppv"] = (vl.amount - vl.at_po).round(2)
    pay = t["payment"].merge(vh[["voucher_id"]], on="voucher_id")
    ml = t["msr_line"].merge(t["msr_header"][["msr_id", "msr_date", "department", "to_location"]],
                             on="msr_id")
    ml = ml[ml.qty_issued > 0]
    ml = ml.assign(expense=ml.item_id.map(lambda i: items.loc[i, "expense_account"] or "6750"),
                   inventory=ml.item_id.map(lambda i: items.loc[i, "account"] or "1220"))

    def last_day(p):
        return p.to_timestamp(how="end").date()

    op = t["opening_stock"].assign(
        inventory=lambda d: d.item_id.map(lambda i: items.loc[i, "account"] or "1220"))
    e = JournalEntry(pd.Timestamp(op.as_of.iloc[0]).date(), "Opening stock at DC1", source="GL",
                     reference="OPEN-STOCK")
    for acct, g in op.groupby("inventory"):
        e.debit(acct, round(g.value.sum(), 2), location="DC1")
    e.credit("3000", round(op.value.sum(), 2))
    gl.post(e)

    for p, g in rc.groupby(month(rc.receipt_date)):
        e = JournalEntry(last_day(p), f"Receipts {p}", source="PO", reference=f"RCV-{p}")
        for acct, gg in g.groupby("account"):
            e.debit(acct, round(gg.value.sum(), 2))
        e.credit("2010", round(g.value.sum(), 2))
        gl.post(e)
    for p, g in vl.groupby(month(vl.posted_date)):
        hdr = vh[month(vh.posted_date) == p]
        e = JournalEntry(last_day(p), f"Supplier invoices {p}", source="AP", reference=f"VCH-{p}")
        e.debit("2010", round(g.at_po.sum(), 2))
        ppv = round(g.ppv.sum(), 2)
        if ppv > 0:
            e.debit("6710", ppv)
        elif ppv < 0:
            e.credit("6710", -ppv)
        if hdr.freight.sum() > 0:
            e.debit("6730", round(hdr.freight.sum(), 2))
        e.credit("2000", round(hdr.total.sum(), 2))
        gl.post(e)
    for p, g in pay.groupby(month(pay.payment_date)):
        e = JournalEntry(last_day(p), f"Supplier payments {p}", source="AP", reference=f"PAY-{p}")
        e.debit("2000", round((g.amount + g.discount).sum(), 2))
        e.credit("1000", round(g.amount.sum(), 2))
        if g.discount.sum() > 0:
            e.credit("6720", round(g.discount.sum(), 2))
        gl.post(e)
    for p, g in ml.groupby(month(ml.msr_date)):
        e = JournalEntry(last_day(p), f"Supplies issued {p}", source="IN", reference=f"MSR-{p}")
        for (acct, dept, loc), gg in g.groupby(["expense", "department", "to_location"]):
            e.debit(acct, round(gg.issued_value.sum(), 2), department=dept, location=loc)
        for acct, gg in g.groupby("inventory"):
            e.credit(acct, round(gg.issued_value.sum(), 2), location="DC1")
        gl.post(e)

    if with_hospital:
        rng = np.random.default_rng(seed)
        months = pd.period_range(t["usage"].week.min(), t["usage"].week.max(), freq="M")
        for p in months:
            ts = p.to_timestamp()
            covid = float(wave_strength(pd.DatetimeIndex([ts + pd.Timedelta(days=14)]))[0])
            elective_gap = 0.35 if pd.Timestamp("2020-03-01") <= ts <= pd.Timestamp("2020-05-31") else 0
            growth = 1 + 0.03 * (ts.year - 2019)
            inpatient = round(21_000_000 * growth * (1 + 0.15 * covid) * rng.normal(1, 0.03), 2)
            outpatient = round(9_000_000 * growth * (1 - elective_gap - 0.1 * covid)
                               * rng.normal(1, 0.04), 2)
            pharmacy = round(2_500_000 * growth * rng.normal(1, 0.03), 2)
            payroll = round(23_500_000 * growth * (1 + 0.12 * covid) * rng.normal(1, 0.02), 2)
            d = last_day(p)
            gl.post(JournalEntry(d, f"Patient revenue {p}", source="GL", reference=f"REV-{p}")
                    .debit("1100", round(inpatient + outpatient + pharmacy, 2))
                    .credit("4000", round(inpatient, 2)).credit("4100", round(outpatient, 2))
                    .credit("4200", round(pharmacy, 2)))
            collected = round((inpatient + outpatient + pharmacy) * 0.97, 2)
            gl.post(JournalEntry(d, f"Patient collections {p}", source="GL", reference=f"COL-{p}")
                    .debit("1000", round(collected, 2)).credit("1100", round(collected, 2)))
            gl.post(JournalEntry(d, f"Payroll {p}", source="GL", reference=f"PR-{p}")
                    .debit("6000", round(payroll, 2)).credit("1000", round(payroll, 2)))
            utilities = round(700_000 * rng.normal(1, 0.05), 2)
            services = round(4_200_000 * rng.normal(1, 0.04), 2)
            gl.post(JournalEntry(d, f"Rent, utilities and services {p}", source="GL",
                                 reference=f"OPS-{p}")
                    .debit("6100", 1_200_000).debit("6200", utilities).debit("6700", services)
                    .credit("1000", round(1_200_000 + utilities + services, 2)))
    return gl

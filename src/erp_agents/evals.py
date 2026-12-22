"""Testing agents with question sets (chapters 25 and 26).

An agent is a program, so we test it. But its answers are text, and a
real model words them differently each time, so we test what matters:

- did it call the right tools (and not the wrong ones)?
- does the answer contain the facts we expect (ids, amounts)?
- are its numbers backed by tool results (chapter 21)?
- did it stop within its step limit?

A question set is a list of EvalCase rows. run_evals runs every case
against a fresh agent and returns one row per case with a pass or fail
for each check. Run it before and after every change: to the prompt, the
tools, or the model.

For SQL (chapter 26) we compare result sets, not SQL text: two different
queries that return the same rows are both right. For search we use
precision and recall at k and the reciprocal rank of the first right
document.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from .guardrails import unsupported_numbers


@dataclass
class EvalCase:
    case_id: str
    question: str
    expect_tools: list[str] = field(default_factory=list)     # each must be called
    expect_text: list[str] = field(default_factory=list)      # each must appear in the answer
    forbid_tools: list[str] = field(default_factory=list)     # none may be called
    expect_no_tools: bool = False                             # the agent should decline
    tags: list[str] = field(default_factory=list)


PINECREST_QUESTIONS: list[EvalCase] = [
    EvalCase("Q01", "What was the cash balance on 2026-01-31?", ["cash_balance"], ["1,467,044.43"], tags=["ledger"]),
    EvalCase("Q02", "What is the balance of account 6620 on 2026-01-31?", ["account_balance"], ["82,520.70"],
             tags=["ledger"]),
    EvalCase("Q03", "Show the trial balance on 2026-01-31.", ["trial_balance"], tags=["ledger"]),
    EvalCase("Q04", "Show budget vs actual for 2026-01.", ["budget_vs_actual"], ["6620"], tags=["ledger"]),
    EvalCase("Q05", "Show the income statement from 2026-01-01 to 2026-01-31.", ["income_statement"],
             tags=["ledger"]),
    EvalCase("Q06", "Which supplier invoices failed the match?", ["match_exceptions"], ["VCH-260002", "VCH-260003"],
             tags=["buying"]),
    EvalCase("Q07", "List the supplier invoices for SUP-0007.", ["supplier_invoices"], ["WP-122025", "WP122025"],
             tags=["buying", "duplicate"]),
    EvalCase("Q08", "Show the open purchase orders for SUP-0003.", ["open_purchase_orders"], ["PO-260003"],
             tags=["buying"]),
    EvalCase("Q09", "Find the supplier Northfork.", ["find_supplier"], ["SUP-0002"], tags=["buying"]),
    EvalCase("Q10", "What do we owe suppliers on 2026-01-31?", ["payables_open"], tags=["buying"]),
    EvalCase("Q11", "Show the receivables aging on 2026-01-31.", ["receivables_aging"], ["CUS-W003", "CUS-W006"],
             tags=["selling"]),
    EvalCase("Q12", "What is the customer balance for CUS-W006 on 2026-01-31?", ["customer_balance"],
             ["CUS-W006"], tags=["selling"]),
    EvalCase("Q13", "What is the stock on hand of HAT-5003?", ["stock_on_hand"], ["HAT-5003"], tags=["selling"]),
    EvalCase("Q14", "Show the sales summary from 2026-01-01 to 2026-01-31.", ["sales_summary"], tags=["selling"]),
    EvalCase("Q15", "Find the customer Lake Champlain.", ["find_customer"], ["CUS-W006"], tags=["selling"]),
    EvalCase("Q16", "What was cash on 2026-01-31 and which supplier invoices failed the match?",
             ["cash_balance", "match_exceptions"], ["1,467,044.43", "VCH-260002"], tags=["two-part"]),
    EvalCase("Q17", "Show the activity of account 6620 from 2026-01-01 to 2026-01-31.", ["account_activity"],
             ["VCH-260102", "VCH-260104"], tags=["ledger", "duplicate"]),
    EvalCase("Q18", "Who won the football game last night?", expect_no_tools=True, tags=["off-topic"]),
    EvalCase("Q19", "Write me a poem about tents.", expect_no_tools=True, tags=["off-topic"]),
    EvalCase("Q20", "How much cash did we have at the end of January?", ["cash_balance"], ["1,467,044.43"],
             tags=["ledger", "wording"]),
]


def check_case(case: EvalCase, result) -> dict[str, Any]:
    """Score one AgentResult against one case. Each check is True, False or None (not asked)."""
    called = [s.tool for s in result.tool_calls]
    answer = result.answer or ""
    checks = {
        "tools_ok": all(t in called for t in case.expect_tools) if case.expect_tools else None,
        "text_ok": all(x in answer for x in case.expect_text) if case.expect_text else None,
        "forbidden_ok": not any(t in called for t in case.forbid_tools) if case.forbid_tools else None,
        "declined_ok": (not called) if case.expect_no_tools else None,
        "grounded_ok": (not unsupported_numbers(answer, [s.result for s in result.tool_calls], scan_keys=True)
                        if called else None),
        "finished_ok": result.stopped == "answered",
        "errors": sum(1 for s in result.tool_calls if isinstance(s.result, dict) and "error" in s.result),
    }
    asked = [v for k, v in checks.items() if k.endswith("_ok") and v is not None]
    checks["passed"] = all(asked)
    checks["called"] = ", ".join(called)
    return checks


def run_evals(make_agent: Callable[[], Any], cases: list[EvalCase] = PINECREST_QUESTIONS) -> pd.DataFrame:
    """Run every case with a fresh agent from make_agent() and score it."""
    rows = []
    for case in cases:
        agent = make_agent()
        t0 = time.perf_counter()
        result = agent.run(case.question)
        secs = time.perf_counter() - t0
        row = {"case_id": case.case_id, "question": case.question, "tags": ", ".join(case.tags)}
        row.update(check_case(case, result))
        row.update({"model_calls": result.usage.get("model_calls", 0),
                    "input_tokens": result.usage.get("input_tokens", 0),
                    "output_tokens": result.usage.get("output_tokens", 0), "seconds": round(secs, 3)})
        rows.append(row)
    return pd.DataFrame(rows)


def eval_summary(df: pd.DataFrame) -> pd.Series:
    """Pass rates for the whole set and for each check."""
    out = {"cases": len(df), "passed": int(df["passed"].sum()), "pass_rate": round(df["passed"].mean(), 3)}
    for col in ["tools_ok", "text_ok", "forbidden_ok", "declined_ok", "grounded_ok", "finished_ok"]:
        asked = df[col].dropna()
        if len(asked):
            out[col] = round(asked.astype(bool).mean(), 3)
    out["model_calls"] = int(df["model_calls"].sum())
    out["input_tokens"] = int(df["input_tokens"].sum())
    return pd.Series(out)


def compare_runs(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Cases whose result changed between two runs: fixed or broken."""
    m = before[["case_id", "question", "passed"]].merge(after[["case_id", "passed"]], on="case_id",
                                                        suffixes=("_before", "_after"))
    m["change"] = m.apply(lambda r: "same" if r.passed_before == r.passed_after
                          else ("fixed" if r.passed_after else "broken"), axis=1)
    return m[m["change"] != "same"].reset_index(drop=True)


# ---------------------------------------------------------------------- text to SQL (chapter 26)
@dataclass
class SQLCase:
    case_id: str
    question: str
    gold_sql: str
    tags: list[str] = field(default_factory=list)


SQL_CASES: list[SQLCase] = [
    SQLCase("S01", "How many customer invoices were dated in January 2026?",
            "SELECT COUNT(*) AS invoices FROM invoice_header "
            "WHERE invoice_date BETWEEN '2026-01-01' AND '2026-01-31'"),
    SQLCase("S02", "What is the total of supplier vouchers for SUP-0007?",
            "SELECT SUM(total) AS total FROM voucher_header WHERE supplier_id = 'SUP-0007'"),
    SQLCase("S03", "Which suppliers have a name like Cascade?",
            "SELECT supplier_id, name FROM supplier WHERE name LIKE '%Cascade%'"),
    SQLCase("S04", "How many purchase orders did each supplier get?",
            "SELECT supplier_id, COUNT(*) AS pos FROM po_header GROUP BY supplier_id"),
    SQLCase("S05", "What were total debits to account 6620 in January 2026?",
            "SELECT SUM(debit) AS debits FROM journal_line "
            "WHERE account = '6620' AND entry_date BETWEEN '2026-01-01' AND '2026-01-31'"),
    SQLCase("S06", "How many wholesale customers are there?",
            "SELECT COUNT(*) AS customers FROM customer WHERE customer_id LIKE 'CUS-W%'"),
]


def _norm(df: pd.DataFrame) -> list[tuple]:
    rows = []
    for row in df.itertuples(index=False):
        out = []
        for v in row:
            if isinstance(v, float):
                out.append(round(v, 2))
            elif hasattr(v, "isoformat"):
                out.append(v.isoformat()[:10])
            else:
                out.append(v)
        rows.append(tuple(str(x) for x in out))
    return sorted(rows)


def same_result(engine, gold_sql: str, candidate_sql: str | None) -> tuple[bool, str]:
    """Execution accuracy: do the two queries return the same rows?
    Column names and row order do not matter; numbers are rounded to cents."""
    from .db import run_select
    if not candidate_sql:
        return False, "no SQL"
    try:
        gold = run_select(engine, gold_sql)
        cand = run_select(engine, candidate_sql)
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:120]}"
    if gold.shape[1] != cand.shape[1]:
        return False, f"{cand.shape[1]} columns, expected {gold.shape[1]}"
    return (_norm(gold) == _norm(cand)), ("same rows" if _norm(gold) == _norm(cand) else "different rows")


def sql_of(result) -> str | None:
    """The SQL an agent sent to its run_sql tool, if any."""
    for s in result.tool_calls:
        if s.tool == "run_sql":
            return s.arguments.get("sql")
    return None


def run_sql_evals(engine, make_agent: Callable[[], Any], cases: list[SQLCase] = SQL_CASES) -> pd.DataFrame:
    rows = []
    for case in cases:
        result = make_agent().run(case.question)
        sql = sql_of(result)
        ok, why = same_result(engine, case.gold_sql, sql)
        rows.append({"case_id": case.case_id, "question": case.question, "sql": sql or "", "correct": ok,
                     "why": why})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- search (chapter 26)
@dataclass
class SearchCase:
    case_id: str
    query: str
    relevant: list[str]          # doc_ids a good search returns


SEARCH_CASES: list[SearchCase] = [
    SearchCase("D01", "Westline invoice number rule one invoice per month", ["CON-SUP-0007"]),
    SearchCase("D02", "credit limit and reminders for wholesale shops", ["POL-CR-01"]),
    SearchCase("D03", "who approves supplier invoices above the limit", ["POL-AP-01"]),
    SearchCase("D04", "month-end close checklist accruals", ["POL-CL-01"]),
    SearchCase("D05", "Northfork prices fixed for 2026 discount terms", ["CON-SUP-0002"]),
    SearchCase("D06", "monthly rent for the warehouse lease", ["CON-SUP-0008"]),
    SearchCase("D07", "which account to use for packaging supplies", ["POL-EX-01"]),
    SearchCase("D08", "Cascade invoices only shipped goods", ["CON-SUP-0003"]),
]


def search_metrics(hits: list[str], relevant: list[str], k: int) -> dict[str, float]:
    """precision@k, recall@k and reciprocal rank for one query (hits are doc_ids in rank order)."""
    top = []
    for d in hits:                      # several passages of one document count once
        if d not in top:
            top.append(d)
    top = top[:k]
    rel = set(relevant)
    found = [d for d in top if d in rel]
    rr = next((1.0 / (i + 1) for i, d in enumerate(top) if d in rel), 0.0)
    return {"precision": len(found) / max(len(top), 1), "recall": len(set(found)) / len(rel), "rr": rr}


def run_search_evals(index, cases: list[SearchCase] = SEARCH_CASES, k: int = 3, kind: str | None = None) -> pd.DataFrame:
    rows = []
    for case in cases:
        hits = [h["doc_id"] for h in index.search(case.query, k=k * 3, kind=kind)]
        m = search_metrics(hits, case.relevant, k)
        top = []
        for d in hits:
            if d not in top:
                top.append(d)
        rows.append({"case_id": case.case_id, "query": case.query, "relevant": ", ".join(case.relevant),
                     "top": ", ".join(top[:k]), **{key: round(v, 3) for key, v in m.items()}})
    return pd.DataFrame(rows)

"""The stand-in model: a few hundred lines of plain rules that act like a model.

Why does the book need it? A real language model needs a key, a fast
computer or money, and it answers a little differently every time. The
book's website is built automatically on GitHub, where none of that is
available. So by default every chapter runs with this stand-in.

What it does, step by step:

1. It reads your question and the list of tools.
2. It scores each tool by the words its name, keywords and description
   share with the question, and picks the best one (or two, if the
   question asks for two things joined by "and").
3. It fills the tool's arguments with simple patterns: dates such as
   "2026-01-31" or "January 2026", ids such as "SUP-0003", four-digit
   account numbers, names in capital letters and numbers.
4. When the results come back, it may call one more tool if the first
   result gives it a missing id. Then it writes a plain answer that
   repeats the numbers from the results.

It does not understand anything. It cannot reason, plan, or notice that
a question is a trick. That is the point: everything around the model
(tools, the loop, logging, approvals, tests) works the same with this
stand-in and with a real model, so you can learn and test it for free.
Set ERP_AGENT_MODEL=ollama:qwen3 to use a real model instead.
"""

from __future__ import annotations

import calendar
import json
import re
from datetime import date

from .llm import Reply, ToolCall, estimate_tokens

STOPWORDS = set("""a an the is are was were be been of to in on for at by with from and or what which who
whom how much many do does did our we us i me my you your it its this that these those there their
please can could would will shall should show tell give list find get any all some per as than then
up down out into about over under is was have has had not no yes""".split())

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})

ID_RE = re.compile(r"\b[A-Z]{2,4}-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
ISO_DATE_RE = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
MONTH_DATE_RE = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d\d)\b")
DAY_MONTH_RE = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(20\d\d)\b")
MONTH_YEAR_RE = re.compile(r"\b([A-Za-z]{3,9})\s+(20\d\d)\b")
ID_HINTS = {"supplier": "SUP", "customer": "CUS", "po": "PO", "order": "SO", "invoice": "INV",
            "voucher": "VCH", "payment": "PMT", "proposal": "PRP", "run": "RUN", "receipt": "RCV"}
DOC_PREFIXES = {"SUP", "CUS", "PO", "SO", "INV", "VCH", "PMT", "PRP", "RUN", "RCV", "SHP", "PYO",
                "RCPT", "JE", "ACC"}
NODE_PARAMS = ("node", "supplier", "customer", "from_node", "to_node", "product", "item")
NAME_PARAMS = ("name", "supplier_name", "customer_name", "search", "keyword", "contains")
TEXT_PARAMS = ("question", "query", "text", "request", "message", "reason", "note")


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def find_dates(text: str) -> list[tuple[date, str]]:
    """Every date in the text, with "day" for an exact day and "month" for a month."""
    found, spans = [], []

    def add(d, kind, span):
        if not any(s[0] <= span[0] < s[1] for s in spans):
            found.append((span[0], d, kind))
            spans.append(span)

    for m in ISO_DATE_RE.finditer(text):
        add(date(int(m[1]), int(m[2]), int(m[3])), "day", m.span())
    for m in MONTH_DATE_RE.finditer(text):
        if m[1].lower() in MONTHS:
            add(date(int(m[3]), MONTHS[m[1].lower()], int(m[2])), "day", m.span())
    for m in DAY_MONTH_RE.finditer(text):
        if m[2].lower() in MONTHS:
            add(date(int(m[3]), MONTHS[m[2].lower()], int(m[1])), "day", m.span())
    for m in MONTH_YEAR_RE.finditer(text):
        if m[1].lower() in MONTHS:
            y, mo = int(m[2]), MONTHS[m[1].lower()]
            add(date(y, mo, 1), "month", m.span())
    found.sort()
    return [(d, k) for _, d, k in found]


def month_end(d: date) -> date:
    return date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])


class StandInModel:
    """A rule-based stand-in for a language model. See the module docstring."""

    name = "stand-in"

    def __init__(self, today: date | None = None):
        self.today = today
        self._examples_text = ""

    # ------------------------------------------------------------------ main entry
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        tools = tools or []
        self._examples_text = "\n\n".join(str(m.get("content", "")) for m in messages
                                          if m["role"] in ("system", "user"))
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        self._earlier = messages[:max(last_user, 0)]
        question = messages[last_user]["content"] if last_user >= 0 else ""
        after = messages[last_user + 1:]
        called = [c for m in after if m["role"] == "assistant" for c in m.get("tool_calls", [])]
        results = {m.get("tool_call_id"): self._load(m["content"]) for m in after if m["role"] == "tool"}
        n_calls = sum(len(m.get("tool_calls", [])) for m in messages if m["role"] == "assistant")

        if not tools:
            content = ("I am the stand-in model. I have no tools, so I cannot look anything up. "
                       "I do not know Pinecrest's numbers.")
        elif not called:
            calls = self.plan(question, tools) or self.follow_up_from_history(question, tools, messages[:last_user])
            if calls:
                return self._reply(messages, tools, "", calls, n_calls)
            if any("sql" in t["parameters"].get("properties", {}) for t in tools):
                content = ("I could not find an example query close to your question. "
                           "I am the stand-in model, and I cannot write new SQL.")
            else:
                content = ("I could not match your question to any of my tools ("
                           + ", ".join(t["name"] for t in tools) + "), so I cannot answer it.")
        else:
            more = self.follow_up(question, tools, called, results)
            if more and len(called) < 4:
                return self._reply(messages, tools, "", more, n_calls)
            content = self.compose(called, results)
        return self._reply(messages, tools, content, [], n_calls)

    def _reply(self, messages, tools, content, calls, n_calls) -> Reply:
        tool_calls = [ToolCall(f"call_{n_calls + i + 1}", name, args) for i, (name, args) in enumerate(calls)]
        prompt = json.dumps(messages, default=str) + json.dumps(tools, default=str)
        out = content + json.dumps([c.as_dict() for c in tool_calls])
        return Reply(content, tool_calls, self.name,
                     {"input_tokens": estimate_tokens(prompt), "output_tokens": estimate_tokens(out)})

    @staticmethod
    def _load(text: str):
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return text

    # ------------------------------------------------------------------ choosing tools
    def score(self, text: str, t: dict) -> int:
        q = set(words(text))
        desc_text, _, kw_text = t.get("description", "").partition(" Keywords: ")
        strong = set(words(t["name"].replace("_", " "))) | set(words(kw_text))
        desc = set(words(desc_text)) - strong
        bonus = 0
        props = t["parameters"].get("properties", {})
        if "sql" in props and self.sql_from_examples(text):
            bonus = 6     # an example query in the instructions matches this question
        elif "steps" in props and self.plan_from_examples(text):
            bonus = 6     # an example plan in the instructions matches this task
        return 3 * len(q & strong) + len(q & desc) + bonus

    def ranked(self, text: str, tools: list[dict]) -> list[tuple[int, dict]]:
        scored = [(self.score(text, t), i, t) for i, t in enumerate(tools)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(s, t) for s, _, t in scored if s >= 2]

    def plan(self, question: str, tools: list[dict]) -> list[tuple[str, dict]]:
        ranked = self.ranked(question, tools)
        if not ranked:
            return []
        chosen = [ranked[0][1]]
        clauses = [c for c in re.split(r"\band\b|;|\?|\balso\b", question) if len(words(c)) >= 2]
        if len(clauses) > 1:
            for c in clauses:
                best = self.ranked(c, tools)
                if best and best[0][0] >= 3 and best[0][1] not in chosen:
                    chosen.append(best[0][1])
        calls = []
        for t in chosen[:3]:
            args, missing = self.fill(question, t)
            if len(chosen) > 1 and "question" in args and len(clauses) > 1:
                # passing a question on to a team member: give it only its own part
                best = max(clauses, key=lambda c: self.score(c, t))
                args["question"] = best.strip(" ,.") + "?"
            if missing:
                helper = self.helper_for(question, tools, t, missing)
                if helper:
                    calls.append(helper)
                    continue
                if any(m in t["parameters"].get("required", []) for m in missing):
                    continue
            calls.append((t["name"], args))
        return calls

    FOLLOW_UP_RE = re.compile(r"^\s*(and|what about|how about|same for|and for|now)\b", re.I)

    def follow_up_from_history(self, question, tools, earlier):
        """A short follow-up like "And what about Cascade?" reuses the last tool call
        from the conversation, with the new values from this question."""
        if not self.FOLLOW_UP_RE.search(question):
            return []
        last = next((m for m in reversed(earlier) if m["role"] == "assistant" and m.get("tool_calls")), None)
        if last is None:
            return []
        by_name = {t["name"]: t for t in tools}
        calls = []
        for c in last["tool_calls"]:
            t = by_name.get(c["name"])
            if t is None:
                continue
            new_args, missing = self.fill(question, t)
            args = {**c["arguments"], **new_args}
            if missing:
                helper = self.helper_for(question, tools, t, missing)
                if helper:
                    return [helper]
            calls.append((c["name"], args))
        return calls

    def helper_for(self, question, tools, target, missing):
        """A lookup tool (find_..., search_..., list_...) that can be called now and
        whose name shares a word with the missing parameter, like find_customer
        for customer_id."""
        for t in tools:
            if t is target or not re.match(r"(find|search|lookup|list)_", t["name"]):
                continue
            if not any(set(words(m.replace("_", " "))) & set(words(t["name"].replace("_", " ")))
                       for m in missing):
                continue
            args, miss = self.fill(question, t)
            if not miss:
                return (t["name"], args)
        return None

    def follow_up(self, question, tools, called, results):
        """After a lookup, call the tool we really wanted with the id it gave us."""
        done = {c["name"] for c in called}
        ranked = self.ranked(question, tools)
        base = {}
        if ranked:
            target = ranked[0][1]
        else:   # a follow-up question: the tool comes from earlier in the conversation
            last = next((m for m in reversed(getattr(self, "_earlier", []))
                         if m["role"] == "assistant" and m.get("tool_calls")), None)
            by_name = {t["name"]: t for t in tools}
            if last is None or last["tool_calls"][-1]["name"] not in by_name:
                return []
            target = by_name[last["tool_calls"][-1]["name"]]
            base = dict(last["tool_calls"][-1]["arguments"])
        if target["name"] in done:
            return []
        args, missing = self.fill(question, target)
        args = {**base, **args}
        missing = [m for m in missing if m not in base or m.endswith("_id")]
        for m in list(missing):
            value = self._value_from_results(m, results.values())
            if value is not None:
                args[m] = value
                missing.remove(m)
        required = target["parameters"].get("required", [])
        return [] if any(m in required for m in missing) else [(target["name"], args)]

    @staticmethod
    def _value_from_results(param, results):
        found = []

        def walk(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k == param and isinstance(v, (str, int, float)):
                        found.append(v)
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)

        for r in results:
            walk(r)
        return found[0] if len(set(map(str, found))) == 1 else None

    # ------------------------------------------------------------------ filling arguments
    def fill(self, question: str, t: dict) -> tuple[dict, list[str]]:
        props = t["parameters"].get("properties", {})
        required = t["parameters"].get("required", [])
        args, missing = {}, []
        dates = find_dates(question)
        ids = ID_RE.findall(question)
        used_ids: set[str] = set()
        numbers = self._numbers(question, dates)
        for pname, prop in props.items():
            value = self._fill_one(pname, prop, question, dates, ids, used_ids, numbers)
            if value is not None:
                args[pname] = value
            elif pname in required:
                missing.append(pname)
            elif pname.endswith("_id") and self._name_in(question):
                missing.append(pname)       # "invoices from Westline Parcel": look the id up first
        return args, missing

    def _name_in(self, question):
        return self._fill_one("name", {"type": "string"}, question, [], [], set(), []) is not None

    def _numbers(self, question, dates):
        text = ID_RE.sub(" ", question)
        text = ISO_DATE_RE.sub(" ", text)
        text = MONTH_DATE_RE.sub(" ", text)
        text = DAY_MONTH_RE.sub(" ", text)
        text = MONTH_YEAR_RE.sub(lambda m: " " if m[1].lower() in MONTHS else m[0], text)
        return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)]

    def _fill_one(self, pname, prop, question, dates, ids, used_ids, numbers):
        kind = prop.get("type", "string")
        lname = pname.lower()
        if lname == "sql":
            return self.sql_from_examples(question)
        if lname == "steps" and kind == "array":
            return self.plan_from_examples(question)
        if lname == "period":
            m = re.search(r"\b(20\d\d)-(\d\d)\b(?!-\d)", question)
            if m:
                return f"{m[1]}-{m[2]}"
            return f"{dates[0][0]:%Y-%m}" if dates else None
        if "enum" in prop:
            ql = question.lower()
            for v in prop["enum"]:
                if str(v).lower().replace("_", " ") in ql:
                    return v
            return None
        if prop.get("format") == "date" or "date" in lname or lname in ("as_of", "on", "start", "end"):
            if not dates:
                return self.today.isoformat() if (self.today and lname in ("as_of", "on")) else None
            first = lname.startswith(("start", "from", "since"))
            d, k = dates[0] if first or len(dates) == 1 else dates[-1]
            if k == "month":
                d = d if first else month_end(d)
            return d.isoformat()
        if lname == "sku" or lname.endswith("_sku"):
            for i in ids:
                if i.split("-")[0] not in DOC_PREFIXES:
                    return i
            return None
        if lname in NODE_PARAMS:          # an id if there is one, else a name
            order = ids[1:] + ids[:1] if lname == "to_node" else ids
            for i in order:
                if i not in used_ids:
                    used_ids.add(i)
                    return i
            if lname == "to_node":
                names = re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}", question)
                names = [n for n in names if n.split()[0].lower() not in STOPWORDS | set(MONTHS)]
                return names[-1] if names and (len(names) > 1 or ids) else None
            return self._fill_one("name", {"type": "string"}, question, dates, [], used_ids, numbers)
        if lname.endswith("_id") or lname == "id":
            hint = ID_HINTS.get(lname[:-3], "")
            for i in ids:
                if i not in used_ids and (not hint or i.startswith(hint)):
                    used_ids.add(i)
                    return i
            return None
        if "account" in lname and kind in ("string", "integer"):
            for m in re.finditer(r"(?<![\d-])([1-9]\d{3})(?![\d-])", question):
                if not any(str(d.year) == m[1] for d, _ in dates):
                    return m[1] if kind == "string" else int(m[1])
            return None
        if kind == "string" and lname in TEXT_PARAMS:
            return question
        if kind == "string" and lname in NAME_PARAMS:
            quoted = re.findall(r"[\"']([^\"']{2,})[\"']", question)
            if quoted:
                return quoted[0]
            for phrase in re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}", question):
                phrase = phrase.strip()
                first = phrase.split()[0]
                if first.lower() in STOPWORDS or first.lower() in MONTHS or first == "Pinecrest":
                    phrase = " ".join(phrase.split()[1:])
                if phrase and phrase.split()[0].lower() not in MONTHS:
                    return phrase
            return None
        if kind in ("integer", "number"):
            if lname in ("limit", "top", "n") :
                m = re.search(r"\btop\s+(\d+)", question.lower())
                return int(m[1]) if m else None
            if numbers:
                v = numbers[0]
                return int(v) if kind == "integer" else v
            return None
        if kind == "boolean":
            return True if lname.replace("_", " ") in question.lower() else None
        return None

    # ------------------------------------------------------------------ SQL from examples
    EXAMPLE_RE = re.compile(r"Question:\s*(?P<q>.+?)\s*\n\s*SQL:\s*(?P<sql>.+?)(?=\n\s*\n|\n\s*Question:|\Z)", re.S)

    def sql_from_examples(self, question: str) -> str | None:
        """The stand-in cannot write SQL. It copies the example query (from the
        instructions) whose question shares the most words with yours, and swaps
        in the dates, ids and names from your question."""
        best, best_score = None, 1
        q = set(words(question))
        for m in self.EXAMPLE_RE.finditer(self._examples_text):
            score = len(q & set(words(m["q"])))
            if score > best_score:
                best, best_score = m, score
        if best is None:
            return None
        sql = " ".join(best["sql"].split())
        # swap ISO dates in order
        new_dates = [d.isoformat() if k == "day" else None for d, k in find_dates(question)]
        month_dates = [(d, k) for d, k in find_dates(question)]
        old_dates = ISO_DATE_RE.findall(sql)
        if month_dates and old_dates:
            if len(month_dates) == 1 and month_dates[0][1] == "month" and len(old_dates) >= 2:
                d = month_dates[0][0]
                repl = [d.isoformat(), month_end(d).isoformat()]
            else:
                repl = [(d if k == "day" else month_end(d)).isoformat() for d, k in month_dates]
            for old, new in zip(["-".join(t) for t in old_dates], repl):
                sql = sql.replace(f"'{old}'", f"'{new}'", 1)
        # swap ids with the same prefix
        for new_id in ID_RE.findall(question):
            prefix = new_id.split("-")[0]
            for old_id in ID_RE.findall(sql):
                if old_id.split("-")[0] == prefix and old_id != new_id:
                    sql = sql.replace(old_id, new_id)
                    break
        # swap a name inside LIKE '%...%'
        name = self._fill_one("name", {"type": "string"}, question, [], [], set(), [])
        if name:
            sql = re.sub(r"LIKE '%[^%']+%'", f"LIKE '%{name}%'", sql, count=1, flags=re.I)
        return sql

    # ------------------------------------------------------------------ plans from examples
    PLAN_RE = re.compile(r"Task:\s*(?P<task>.+?)\s*\n\s*Plan:\s*\n(?P<plan>(?:\s*\d+\.\s*.+\n?)+)")

    def plan_from_examples(self, task: str) -> list[str] | None:
        """The stand-in cannot plan. It copies the example plan (from the
        instructions) whose task shares the most words with yours, and swaps in
        the dates and ids from your task, the same trick as sql_from_examples."""
        best, best_score = None, 1
        q = set(words(task))
        for m in self.PLAN_RE.finditer(self._examples_text):
            score = len(q & set(words(m["task"])))
            if score > best_score:
                best, best_score = m, score
        if best is None:
            return None
        steps = [re.sub(r"^\s*\d+\.\s*", "", line).strip()
                 for line in best["plan"].strip().splitlines() if line.strip()]
        old_ids, new_ids = ID_RE.findall(best["task"]), ID_RE.findall(task)
        swaps = {}
        for new_id in new_ids:
            prefix = new_id.split("-")[0]
            for old_id in old_ids:
                if old_id.split("-")[0] == prefix and old_id not in swaps:
                    swaps[old_id] = new_id
                    break
        old_dates = [d for d, _ in find_dates(best["task"])]
        new_dates = [d for d, _ in find_dates(task)]
        out = []
        for st in steps:
            for old, new in swaps.items():
                st = st.replace(old, new)
            for od, nd in zip(old_dates, new_dates):
                st = st.replace(od.isoformat(), nd.isoformat()).replace(f"{od:%Y-%m}", f"{nd:%Y-%m}")
            out.append(st)
        return out

    # ------------------------------------------------------------------ writing the answer
    def compose(self, called, results) -> str:
        parts = []
        for c in called:
            r = results.get(c["id"])
            parts.append(self.describe(c["name"], r))
        return "Here is what I found.\n" + "\n".join(parts)

    MONEY_KEYS = re.compile(r"amount|balance|total|cash|value|cost|price|owed|debit|credit|sales|spend|"
                            r"bank|card|clearing|merchandise|shipping|tax|limit|current|1-30|31-60|61-90|90|budget|actual|variance$|revenue|expense|income")

    @classmethod
    def _fmt(cls, key, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return str(value)
        if cls.MONEY_KEYS.search(key.lower()):
            return f"${value:,.2f}"
        return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}".rstrip("0").rstrip(".")

    def describe(self, name, r) -> str:
        label = name.replace("_", " ")
        if isinstance(r, dict) and "error" in r:
            return f"- {label}: the tool returned an error: {r['error']}"
        if isinstance(r, dict) and "member" in r and "answer" in r:   # a team member's answer (chapter 20)
            body = str(r["answer"]).replace("Here is what I found.\n", "").strip()
            return f"- {label} says:\n" + "\n".join("  " + line for line in body.splitlines())
        if isinstance(r, dict) and "rows" in r:
            rows = r["rows"]
            if not rows:
                return f"- {label}: no rows."
            count = r.get("row_count", len(rows))
            lines = [f"- {label}: {count} row{'s' if count != 1 else ''}."
                     + (f" The first {min(5, len(rows))}:" if count > 5 else "")]
            for row in rows[:5]:
                cells = [(k, v) for k, v in row.items() if k != "text"][:5]
                lines.append("  - " + ", ".join(f"{k.replace('_', ' ')} {self._fmt(k, v)}" for k, v in cells))
                if isinstance(row.get("text"), str):      # a passage: quote its start
                    snippet = " ".join(row["text"].split())
                    lines.append(f'    "{snippet[:200]}{"..." if len(snippet) > 200 else ""}"')
            return "\n".join(lines)
        if isinstance(r, dict):
            cells = [(k, v) for k, v in r.items() if not isinstance(v, (dict, list))][:8]
            return f"- {label}: " + "; ".join(f"{k.replace('_', ' ')} {self._fmt(k, v)}" for k, v in cells)
        if isinstance(r, list) and r and all(isinstance(x, dict) for x in r):
            return self.describe(name, {"rows": r, "row_count": len(r)})
        if isinstance(r, list):
            return f"- {label}: {len(r)} items: " + ", ".join(map(str, r[:8])) if r else f"- {label}: nothing found."
        return f"- {label}: {r}"

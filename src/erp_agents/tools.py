"""Tools: plain Python functions that an agent may call.

A model cannot read our database. It can only ask us to run a function
and read what comes back. To ask, it needs a description of each
function: its name, what it does, and its parameters as JSON Schema.
The `@tool` decorator builds that description from the function's type
hints and docstring, so the code and its description never drift apart.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, get_type_hints

import pandas as pd
from pydantic import ValidationError, create_model

MAX_ROWS = 50


def to_jsonable(obj: Any, max_rows: int = MAX_ROWS) -> Any:
    """Turn ERP objects (Decimal, date, DataFrame, dataclass) into plain JSON values."""
    if isinstance(obj, Decimal):
        return round(float(obj), 2)
    if isinstance(obj, float):
        return round(obj, 2)
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.date().isoformat() if isinstance(obj, (datetime, pd.Timestamp)) else obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, pd.DataFrame):
        rows = obj.head(max_rows).to_dict(orient="records")
        out = {"rows": to_jsonable(rows, max_rows), "row_count": len(obj)}
        if len(obj) > max_rows:
            out["note"] = f"Only the first {max_rows} of {len(obj)} rows are shown."
        return out
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict(), max_rows)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj), max_rows)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, max_rows) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, max_rows) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):   # numpy numbers
        return to_jsonable(obj.item(), max_rows)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a docstring into its description and its "Args:" lines."""
    doc = inspect.cleandoc(doc or "")
    desc_part, _, args_part = doc.partition("Args:")
    description = " ".join(desc_part.split())
    params = {}
    for line in args_part.splitlines():
        m = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?:\s*(.+)", line)
        if m:
            params[m.group(1)] = m.group(2).strip()
    return description, params


@dataclasses.dataclass
class Tool:
    """One function an agent may call, with the description the model reads."""
    name: str
    description: str
    fn: Callable
    parameters: dict
    writes: bool = False            # True if the tool changes data (Part 3 and later)
    keywords: tuple[str, ...] = ()  # extra words that help the stand-in model pick this tool
    _model: Any = None

    def schema(self) -> dict:
        """What the model sees: name, description and JSON Schema parameters."""
        desc = self.description
        if self.keywords:
            desc += " Keywords: " + ", ".join(self.keywords) + "."
        return {"name": self.name, "description": desc, "parameters": self.parameters}

    def validate(self, arguments: dict) -> dict:
        """Check and convert the model's arguments (text "2026-01-31" becomes a date)."""
        obj = self._model(**(arguments or {}))
        return {k: getattr(obj, k) for k in type(obj).model_fields}

    def __call__(self, **kwargs):
        return self.fn(**kwargs)


def tool(fn: Callable | None = None, *, name: str | None = None, description: str | None = None,
         writes: bool = False, keywords: tuple[str, ...] | list[str] = ()):
    """Turn a function into a Tool. Use as @tool or @tool(writes=True)."""

    def wrap(f: Callable) -> Tool:
        hints = get_type_hints(f)
        doc_desc, doc_params = _parse_docstring(f.__doc__ or "")
        fields = {}
        for pname, p in inspect.signature(f).parameters.items():
            ann = hints.get(pname, str)
            default = ... if p.default is inspect.Parameter.empty else p.default
            fields[pname] = (ann, default)
        model = create_model(f"{f.__name__}_args", **fields)
        schema = model.model_json_schema()
        props = schema.get("properties", {})
        for pname, prop in props.items():
            prop.pop("title", None)
            if pname in doc_params:
                prop["description"] = doc_params[pname]
            # pydantic writes "anyOf [X, null]" for optional values; keep it simple for models
            if "anyOf" in prop:
                kinds = [a for a in prop["anyOf"] if a.get("type") != "null"]
                if len(kinds) == 1:
                    prop.update(kinds[0])
                    del prop["anyOf"]
        params = {"type": "object", "properties": props}
        if schema.get("required"):
            params["required"] = schema["required"]
        if "$defs" in schema:
            params["$defs"] = schema["$defs"]
        return Tool(name or f.__name__, description or doc_desc or f.__name__, f, params,
                    writes, tuple(keywords), model)

    return wrap(fn) if fn is not None else wrap


class ToolBox:
    """The set of tools one agent may use."""

    def __init__(self, tools=()):
        self.tools: dict[str, Tool] = {}
        for t in tools:
            self.add(t)

    def add(self, t: Tool | Callable) -> Tool:
        t = t if isinstance(t, Tool) else tool(t)
        self.tools[t.name] = t
        return t

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def __getitem__(self, name: str) -> Tool:
        return self.tools[name]

    def __len__(self) -> int:
        return len(self.tools)

    @property
    def names(self) -> list[str]:
        return list(self.tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, arguments: dict | None = None) -> Any:
        """Run a tool and always return JSON-safe data.

        Mistakes do not crash the agent. An unknown tool, bad arguments or an
        error inside the tool come back as {"error": ...}, so the model can
        read what went wrong and try again or explain it.
        """
        if name not in self.tools:
            return {"error": f"There is no tool called {name!r}.", "known_tools": self.names}
        t = self.tools[name]
        try:
            kwargs = t.validate(arguments or {})
        except ValidationError as e:
            problems = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]
            return {"error": "The arguments are not valid.", "problems": problems}
        try:
            return to_jsonable(t.fn(**kwargs))
        except Exception as e:   # the model reads the error and decides what to do
            return {"error": f"{type(e).__name__}: {e}"}


def as_text(result: Any) -> str:
    """Tool results travel back to the model as JSON text."""
    return json.dumps(result, default=str)

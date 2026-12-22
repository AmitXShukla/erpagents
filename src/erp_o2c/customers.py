"""Small helpers for customer data.

Customer records hold personal data: names, emails and addresses. Keep
as little as you need, show it to as few people as you can, and clean it
so one person does not end up as three customers.
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd


def normalize_email(email: str) -> str:
    """Lower case, no spaces. 'Maya.Chen@Example.com ' -> 'maya.chen@example.com'."""
    return (email or "").strip().lower()


def mask_email(email: str) -> str:
    """Show enough to recognise an email, not enough to use it: m***@example.com."""
    email = normalize_email(email)
    if "@" not in email:
        return ""
    name, domain = email.split("@", 1)
    return f"{name[:1]}***@{domain}"


def email_key(email: str, salt: str = "pinecrest") -> str:
    """A stable key for joining or counting customers without keeping the email
    itself in an analytics table (a salted SHA-256 hash, first 16 characters)."""
    return hashlib.sha256((salt + normalize_email(email)).encode()).hexdigest()[:16]


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z ]", "", (name or "").lower()).strip()


def duplicate_customers(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that share a normalized email, or the same name in the same state.

    frame needs columns customer_id, name, email, state. Returns the
    suspected duplicates with the key they share, for a person to review.
    """
    df = frame.copy()
    df["email_norm"] = df.email.map(normalize_email)
    df["name_state"] = df.name.map(normalize_name) + "|" + df.state.fillna("")
    by_email = df[df.email_norm.ne("") & df.duplicated("email_norm", keep=False)].assign(match="email")
    by_name = df[df.duplicated("name_state", keep=False)].assign(match="name and state")
    out = pd.concat([by_email, by_name]).drop_duplicates(["customer_id", "match"])
    return out.sort_values(["match", "email_norm", "name_state"])[
        ["customer_id", "name", "email", "state", "match"]].reset_index(drop=True)

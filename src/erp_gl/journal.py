"""Journal entries: the only way money moves in the ledger.

A journal entry has a header (date, description, source) and two or
more lines. Each line debits or credits one account. The golden rule:
total debits must equal total credits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from itertools import count

CENT = Decimal("0.01")
_next_id = count(1)


def money(value) -> Decimal:
    """Turn any number into a Decimal rounded to cents.

    We pass through str() so that 0.1 becomes Decimal('0.1'),
    not Decimal('0.1000000000000000055511151231257827...').
    """
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


class UnbalancedEntryError(ValueError):
    """Raised when debits and credits of an entry do not match."""


@dataclass
class JournalLine:
    account: str
    debit: Decimal = Decimal("0.00")
    credit: Decimal = Decimal("0.00")
    department: str | None = None
    location: str | None = None
    memo: str = ""

    def __post_init__(self):
        self.debit = money(self.debit)
        self.credit = money(self.credit)
        if self.debit < 0 or self.credit < 0:
            raise ValueError("Debit and credit amounts cannot be negative.")
        if self.debit and self.credit:
            raise ValueError("A line is either a debit or a credit, not both.")
        if not self.debit and not self.credit:
            raise ValueError("A line needs an amount.")

    @property
    def amount(self) -> Decimal:
        """Signed amount: debit is positive, credit is negative."""
        return self.debit - self.credit


@dataclass
class JournalEntry:
    entry_date: date
    description: str
    lines: list[JournalLine] = field(default_factory=list)
    source: str = "GL"          # which module created it: GL, AP, AR, PAYROLL...
    reference: str = ""         # source document number, like an invoice number
    entry_id: int = field(default_factory=lambda: next(_next_id))
    status: str = "draft"       # draft -> posted

    def debit(self, account, amount, **dims):
        self.lines.append(JournalLine(account, debit=amount, **dims))
        return self

    def credit(self, account, amount, **dims):
        self.lines.append(JournalLine(account, credit=amount, **dims))
        return self

    @property
    def total_debits(self) -> Decimal:
        return sum((l.debit for l in self.lines), Decimal("0.00"))

    @property
    def total_credits(self) -> Decimal:
        return sum((l.credit for l in self.lines), Decimal("0.00"))

    def is_balanced(self) -> bool:
        return len(self.lines) >= 2 and self.total_debits == self.total_credits

    def validate(self, chart=None) -> None:
        if len(self.lines) < 2:
            raise UnbalancedEntryError("An entry needs at least two lines.")
        if self.total_debits != self.total_credits:
            diff = self.total_debits - self.total_credits
            raise UnbalancedEntryError(
                f"Entry '{self.description}' is out of balance by {diff}: "
                f"debits {self.total_debits}, credits {self.total_credits}"
            )
        if chart is not None:
            for line in self.lines:
                if line.account not in chart:
                    raise ValueError(f"Unknown account {line.account}")
                if not chart[line.account].active:
                    raise ValueError(f"Account {line.account} is not active")

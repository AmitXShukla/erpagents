"""Pinecrest's documents, and a simple search over them.

Much of what a finance team needs is not in a table: the rule in the
accounts payable policy, the price in a supplier contract, the payment
terms in a lease, the lines printed on a supplier's invoice. This module
writes those documents as plain text (all sample data, made to agree with
the ERP data) and builds a search index over them.

The search uses TF-IDF from scikit-learn: it scores a passage by the
words it shares with the question, giving more weight to rare words. It
runs on any laptop with no model download. Chapter 10 also explains
embeddings, which match by meaning instead of by exact words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .company import CATEGORY_SUPPLIER, PinecrestERP
from .tools import Tool, tool


@dataclass
class Document:
    doc_id: str
    kind: str            # policy, contract, invoice
    title: str
    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class Passage:
    doc_id: str
    kind: str
    title: str
    chunk: int
    text: str


POLICIES = {
    "POL-AP-01": ("Accounts payable policy", """
Pinecrest Outfitters accounts payable policy. Owner: Dana Brooks, controller. Effective 1 January 2026.

1. Every supplier invoice for goods must match its purchase order and the goods receipt before it is paid
(three-way match). A price difference is accepted when it is within 2 percent of the PO price and not more
than 5 dollars on the line. A quantity can only be paid when it has been received.

2. Invoices that fail the match are held as match exceptions. The buyer (Sam Whitfield) must resolve a price
exception within 3 working days, by asking the supplier for a corrected invoice or by approving the new price
in writing. When a supplier offers an early payment discount, exceptions on that supplier are resolved first so
the discount is not lost.

3. Duplicate check: before an invoice is entered, the clerk searches for invoices from the same supplier with the
same amount in the last 90 days. Invoice numbers are compared after removing spaces, dashes, slashes and other
marks. A possible duplicate is never paid until the controller has reviewed it.

4. Invoices without a purchase order (rent, utilities, carrier bills, packaging) need the approval of the
department manager. Carrier bills are checked against the carrier's monthly shipment report.

5. Payment runs happen every second Friday. Early payment discounts are always taken when the invoice is approved
in time. Payments are made by ACH to the bank account on file. A change of bank details must be confirmed by phone
with a known contact at the supplier before it is used.

6. Approval limits for invoices and payments: up to 5,000 dollars the AP clerk; up to 50,000 dollars the
controller; above 50,000 dollars the chief financial officer (Grace Kim).
"""),
    "POL-CR-01": ("Credit and collections policy", """
Pinecrest Outfitters credit and collections policy for wholesale customers. Owner: Priya Raman. Effective 1 January 2026.

1. Wholesale shops buy on terms of net 30 or net 45. Some shops get 2 percent off when they pay within 10 days.

2. Each shop has a credit limit. A new order is placed on credit hold when the shop's open invoices plus open
orders would go above its limit, or when any invoice is more than 30 days past due.

3. Reminders: a friendly reminder at 1 to 30 days past due, a second notice at 31 to 60 days, and a final notice
with all orders on hold after 61 days. Every reminder is reviewed by Priya Raman before it is sent.

4. Only the credit manager can release a credit hold. A release must have a written reason.

5. Balances more than 120 days past due are reviewed for write-off with the controller.
"""),
    "POL-CL-01": ("Month-end close checklist", """
Pinecrest Outfitters month-end close checklist. Owner: Dana Brooks.

Day 1: post all supplier invoices received by the last day of the month. Accrue for goods received but not
invoiced (GR/IR stays open) and for services used but not yet billed, such as utilities.
Day 2: reconcile the bank account, card clearing, accounts receivable, accounts payable and GR/IR to their
sub-ledgers. Review match exceptions and possible duplicate payments.
Day 3: compare every income statement account with the budget. Explain any variance above 10 percent and above
2,000 dollars in a short note.
Day 4: the controller reviews and the CFO approves the close. The period is locked.
"""),
    "POL-EX-01": ("Expense coding guide", """
Pinecrest Outfitters expense coding guide.

6100 Rent: the monthly lease payment for the Denver head office and fulfillment space.
6200 Utilities: electricity, gas and water for the fulfillment centers. Bills arrive in the following month.
6620 Outbound shipping: what carriers charge to deliver customer orders. Westline Parcel bills monthly.
6630 Packaging supplies: boxes, tape and filler.
6730 Freight in: delivery charges on supplier invoices for merchandise.
1300 Inventory: merchandise bought for resale, at purchase order cost.
"""),
}


def _contract_texts(erp: PinecrestERP) -> list[Document]:
    docs = []
    p2p = erp.p2p
    for sid in sorted(set(CATEGORY_SUPPLIER.values())):
        s = p2p.suppliers[sid]
        prices = [p for p in erp.o2c.products.values() if CATEGORY_SUPPLIER[p.category] == sid]
        price_lines = "\n".join(f"- {p.sku} {p.name}: {p.unit_cost:.2f} dollars per unit" for p in prices)
        terms = f"net {s.payment_terms_days} days"
        if s.discount_pct:
            terms = (f"{float(s.discount_pct) * 100:.0f} percent discount if paid within {s.discount_days} days, "
                     f"otherwise net {s.payment_terms_days} days")
        special = ""
        if sid == "SUP-0003":
            special = ("\nInvoicing: the supplier invoices only goods that have shipped. Goods for two locations "
                       "may ship separately and must then be invoiced separately.")
        if sid == "SUP-0002":
            special = ("\nPrice changes: prices are fixed for 2026. Any change needs a signed amendment at least "
                       "60 days before it applies.")
        text = (f"Supply agreement between Pinecrest Outfitters and {s.name} ({s.city}, {s.state}), supplier id "
                f"{sid}, valid 1 January 2026 to 31 December 2026.\n"
                f"Products: {s.category}. Prices are fixed for the year, in US dollars, delivered to Denver or Reno:\n"
                f"{price_lines}\n"
                f"Payment terms: {terms}. Payment by ACH to the account on file.{special}\n"
                f"Lead time: about {erp.notes['lead_days'][sid]} days from purchase order to delivery.")
        docs.append(Document(f"CON-{sid}", "contract", f"Supply agreement with {s.name}", text,
                             {"supplier_id": sid}))
    docs.append(Document("CON-SUP-0007", "contract", "Carrier agreement with Westline Parcel", """
Carrier agreement between Pinecrest Outfitters and Westline Parcel (Reno, NV), supplier id SUP-0007, 2026.
Westline Parcel delivers customer orders from the Denver and Reno fulfillment centers at the rates in its zone rate card.
Westline sends one invoice per calendar month, for all shipments of that month, within 10 days after the month ends.
The invoice number is WP- followed by the month and year of service, for example WP-122025 for December 2025.
Payment terms: net 15 days. Disputed amounts must be raised within 30 days of the invoice date.
""".strip(), {"supplier_id": "SUP-0007"}))
    docs.append(Document("CON-SUP-0008", "contract", "Lease with Arapahoe Industrial Properties", """
Lease between Arapahoe Industrial Properties (landlord, supplier id SUP-0008) and Pinecrest Outfitters (tenant)
for the Denver head office and fulfillment space. Term: 1 January 2025 to 31 December 2029.
Monthly rent: 18,500 dollars, due on the first day of each month, payable within 10 days.
Utilities are not included and are billed by the utility companies directly to the tenant.
""".strip(), {"supplier_id": "SUP-0008"}))
    return docs


def _invoice_texts(erp: PinecrestERP) -> list[Document]:
    """Each supplier invoice, written out the way the supplier printed it."""
    docs = []
    for v in sorted(erp.p2p.invoices.values(), key=lambda x: x.voucher_id):
        s = v.supplier
        rows = []
        for il in v.lines:
            if il.po_line is not None and v.po is not None:
                pl = v.po.line(il.po_line)
                rows.append(f"{pl.item_id} ship to {pl.location}: {il.qty:g} x {il.unit_price:.2f} = {il.amount:.2f}")
            else:
                rows.append(f"Services: {il.qty:g} x {il.unit_price:.2f} = {il.amount:.2f}")
        po_ref = f"Your purchase order: {v.po.po_id}\n" if v.po else ""
        text = (f"INVOICE {v.invoice_no}\nFrom: {s.name}, {s.city}, {s.state}\nTo: Pinecrest Outfitters, Denver, CO\n"
                f"Invoice date: {v.invoice_date:%d %B %Y}\n{po_ref}"
                + "\n".join(rows)
                + (f"\nFreight: {v.freight:.2f}" if v.freight else "")
                + f"\nTotal due: {v.total:.2f} US dollars\nPayment terms: net {s.payment_terms_days} days"
                + (f", {float(s.discount_pct) * 100:.0f}% if paid within {s.discount_days} days" if s.discount_pct else "")
                + f"\nRemit to: {s.remit_to}")
        docs.append(Document(f"DOC-{v.voucher_id}", "invoice", f"Invoice {v.invoice_no} from {s.name}", text,
                             {"voucher_id": v.voucher_id, "supplier_id": s.supplier_id}))
    return docs


def pinecrest_documents(erp: PinecrestERP) -> list[Document]:
    """All sample documents: 4 policies, 7 contracts and one text per supplier invoice."""
    docs = [Document(k, "policy", t, body.strip()) for k, (t, body) in POLICIES.items()]
    return docs + _contract_texts(erp) + _invoice_texts(erp)


def chunk_document(doc: Document, max_words: int = 90, overlap: int = 20) -> list[Passage]:
    """Split a document into overlapping passages of about max_words words, keeping lines together."""
    lines = [l for l in doc.text.splitlines() if l.strip()]
    passages, current, n = [], [], 0
    for line in lines:
        current.append(line)
        if sum(len(l.split()) for l in current) >= max_words:
            passages.append(Passage(doc.doc_id, doc.kind, doc.title, n, "\n".join(current)))
            n += 1
            keep, words_kept = [], 0
            for l in reversed(current):          # carry the last lines over as overlap
                if words_kept >= overlap:
                    break
                keep.insert(0, l)
                words_kept += len(l.split())
            current = keep if len(keep) < len(current) else []
    if current and (not passages or "\n".join(current) not in passages[-1].text):
        passages.append(Passage(doc.doc_id, doc.kind, doc.title, n, "\n".join(current)))
    return passages


class DocumentIndex:
    """A TF-IDF search index over passages."""

    def __init__(self, documents: list[Document], max_words: int = 90, overlap: int = 20):
        self.documents = {d.doc_id: d for d in documents}
        self.passages = [p for d in documents for p in chunk_document(d, max_words, overlap)]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                          token_pattern=r"(?u)\b[\w-]+\b")
        texts = [f"{p.title}\n{p.text}" for p in self.passages]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, k: int = 3, kind: str | None = None) -> list[dict]:
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        order = np.argsort(-scores)
        out = []
        for i in order:
            p = self.passages[i]
            if scores[i] <= 0 or (kind and p.kind != kind):
                continue
            out.append({"doc_id": p.doc_id, "title": p.title, "kind": p.kind, "chunk": p.chunk,
                        "score": round(float(scores[i]), 3), "text": p.text})
            if len(out) == k:
                break
        return out


def document_tools(index: DocumentIndex) -> list[Tool]:

    @tool(keywords=("policy", "contract", "rule", "terms", "agreement", "document", "says", "allowed", "search"))
    def search_documents(query: str, kind: str | None = None) -> list[dict]:
        """Search Pinecrest's policies, supplier contracts and supplier invoice texts. Returns the best passages with their document id, so the answer can quote its source.

        Args:
            query: What to look for, in plain words, like "duplicate invoice check".
            kind: Only one kind of document: policy, contract or invoice. Leave out to search all.
        """
        return index.search(query, k=3, kind=kind)

    @tool(keywords=("document", "read", "full", "text"))
    def get_document(doc_id: str) -> dict:
        """The full text of one document.

        Args:
            doc_id: The document id from a search result, like POL-AP-01 or CON-SUP-0002.
        """
        d = index.documents.get(doc_id)
        if d is None:
            raise ValueError(f"No document {doc_id}.")
        return {"doc_id": d.doc_id, "kind": d.kind, "title": d.title, "text": d.text}

    return [search_documents, get_document]

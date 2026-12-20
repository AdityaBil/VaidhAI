"""Task 4/5: dynamic extraction of payment fields and client comparison.

Values come only from the selected document's extracted text. Reference files are
used for checking/evaluation, never to populate these answers.
"""
from __future__ import annotations

import re
from typing import Any

from . import config
from .matter_access import AccessDenied, MatterAccess
from .utils import read_json, sentence_spans

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
DATE_RE = re.compile(rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b")
AMOUNT_RE = r"(?:INR|Rs\.?|₹)\s*[\d,]+(?:\.\d+)?"

FULL_PAY_RE = re.compile(r"(?:payment was completed in full|paid in full|fully paid|payment was made in full)", re.I)
PARTIAL_PAY_RE = re.compile(r"(?:received only|only\s+(?:INR|Rs\.?|₹)\s*[\d,]+|remains\s+unpaid|not been fully paid|partially paid|part[- ]payment|disputes? the remaining)", re.I | re.S)
PAY_AMOUNT_PATTERNS = [
    re.compile(rf"(?:received|paid|receiving|paying)\s+(?:only\s+)?({AMOUNT_RE})", re.I),
    re.compile(rf"({AMOUNT_RE})\s*(?:was|has been|is|were)?\s*(?:paid|received)", re.I),
]
MISSING_DATE_RE = re.compile(r"(?:does not (?:state|record|mention)|not (?:stated|recorded|mentioned)|missing).{0,80}(?:date|receipt)|(?:date|receipt).{0,80}(?:does not|not stated|not recorded|missing)", re.I | re.S)
NOT_PAYMENT_SENTENCE_RE = re.compile(r"(?:invoice was issued|payment was due|invoice is for|total invoice amount)", re.I)


def _evidence(doc: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    return {
        "document_id": doc["document_id"],
        "version_id": doc["version_id"],
        "page": doc.get("page", 1),
        "offset_start": start,
        "offset_end": end,
        "exact_text": doc["text"][start:end],
        "offset_representation": "native_pdf_page_text",
        "source_file": doc["path"],
    }


def _parse_amount(raw: str) -> int:
    digits = re.sub(r"[^\d]", "", raw)
    return int(digits) if digits else 0


def _iso_date(display: str | None) -> str | None:
    """Convert '28 March 2026' to ISO '2026-03-28' for comparison/storage; display stays human-readable."""
    if not display:
        return None
    months = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
                                             "August", "September", "October", "November", "December"], start=1)}
    m = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", display.strip())
    if not m or m.group(2).capitalize() not in months:
        return display
    return f"{int(m.group(3)):04d}-{months[m.group(2).capitalize()]:02d}-{int(m.group(1)):02d}"


def extract_payment_fields(doc: dict[str, Any]) -> dict[str, Any]:
    """Extract payment status, amount paid and payment date from one document."""
    text = doc["text"]
    sents = sentence_spans(text)

    status = None
    status_ev = None
    for s, e, sent in sents:
        if FULL_PAY_RE.search(sent):
            status = "full_payment_asserted"
            status_ev = _evidence(doc, s, e)
            break
    if status is None:
        for s, e, sent in sents:
            if PARTIAL_PAY_RE.search(sent):
                status = "partial_payment_asserted"
                status_ev = _evidence(doc, s, e)
                break

    amount = None
    amount_ev = None
    amount_sentence: tuple[int, int, str] | None = None
    candidates: list[tuple[int, int, str, int, str]] = []
    for s, e, sent in sents:
        if NOT_PAYMENT_SENTENCE_RE.search(sent):
            continue
        for pat in PAY_AMOUNT_PATTERNS:
            m = pat.search(sent)
            if m:
                # exact span of the amount inside the source sentence
                amt_text = m.group(1)
                amt_off = s + m.start(1)
                candidates.append((s, e, sent, _parse_amount(amt_text), amt_text))
                break
    if candidates:
        # Prefer a sentence that states a payment date; otherwise first payment sentence
        chosen = candidates[0]
        for c in candidates:
            if DATE_RE.search(c[2]):
                chosen = c
                break
        s, e, sent, amount, amt_text = chosen
        amount_sentence = (s, e, sent)
        # evidence is the full sentence containing the amount
        amount_ev = _evidence(doc, s, e)

    payment_date = None
    payment_date_ev = None
    missing_date_ev = None
    if amount_sentence is not None:
        s, e, sent = amount_sentence
        # Only a date directly attached to paid/received counts as the payment date
        m = re.search(rf"(?:paid|received)(?:\s+\w+){{0,3}}\s+on\s+(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})", sent, re.I)
        if m:
            ds = s + m.start(1)
            de = s + m.end(1)
            payment_date = text[ds:de]
            # evidence for the date is the full payment sentence (same span as the amount assertion)
            payment_date_ev = _evidence(doc, s, e)
    if payment_date is None:
        for s, e, sent in sents:
            if MISSING_DATE_RE.search(sent) and re.search(r"date|receipt", sent, re.I):
                missing_date_ev = _evidence(doc, s, e)
                break

    return {
        "document_id": doc["document_id"],
        "version_id": doc["version_id"],
        "matter_id": doc.get("matter_id"),
        "title": doc.get("title"),
        "source_file": doc["path"],
        "payment_status": {
            "value": status or "not_extracted",
            "evidence": status_ev,
            "assertion_label": "party_assertion_not_court_finding",
        },
        "amount_paid": {
            "value": amount,
            "currency": "INR",
            "display": f"INR {amount:,}" if amount is not None else "missing",
            "evidence": amount_ev,
            "assertion_label": "party_assertion_not_court_finding",
        },
        "payment_date": {
            "value": _iso_date(payment_date),  # ISO date, or None -> JSON null / shown as "missing"
            "display": payment_date if payment_date else "missing",
            "evidence": payment_date_ev if payment_date else missing_date_ev,
            "note": (
                "No payment date is stated for the asserted receipt; invoice/due dates are not substituted."
                if payment_date is None and missing_date_ev is not None
                else ("Payment date is stated by this party." if payment_date else "Not stated in this document.")
            ),
        },
    }


def compare_client_accounts(matter_id: str, access: MatterAccess, response_version: str | None = None) -> dict[str, Any]:
    """Compare the petition and the selected response for a client, using only that client's documents."""
    docs = access.documents_for_matter(matter_id)
    petition = next((d for d in docs if d["document_id"].endswith("petition")), None)
    responses = [d for d in docs if "response" in d["document_id"]]
    if response_version is None and responses:
        response_version = access.active_version(matter_id, responses[0]["document_id"])
    response = next((d for d in responses if d["version_id"] == response_version), None)
    if response is None and responses:
        response = responses[0]

    out: dict[str, Any] = {
        "matter_id": matter_id,
        "documents_considered": [d["document_id"] + ":" + d["version_id"] for d in docs],
        "petition": extract_payment_fields(petition) if petition else None,
        "response": extract_payment_fields(response) if response else None,
        "comparison": [],
        "disclaimer": "Both columns are party assertions. No court finding resolves the conflict.",
    }
    if petition and response:
        pet = out["petition"]
        resp = out["response"]
        if pet["payment_status"]["value"] != resp["payment_status"]["value"]:
            out["comparison"].append({
                "field": "payment_status",
                "values": [pet["payment_status"]["value"], resp["payment_status"]["value"]],
                "result": "conflicting_assertions_no_court_finding",
            })
        if pet["amount_paid"]["value"] != resp["amount_paid"]["value"]:
            out["comparison"].append({
                "field": "amount_paid",
                "values": [pet["amount_paid"]["value"], resp["amount_paid"]["value"]],
                "result": "conflicting_assertions_no_court_finding",
            })
        if pet["payment_date"]["value"] is None and resp["payment_date"]["value"] is not None:
            out["comparison"].append({
                "field": "payment_date",
                "values": [None, resp["payment_date"]["value"]],
                "result": "one_missing_one_asserted",
            })
        elif pet["payment_date"]["value"] != resp["payment_date"]["value"]:
            out["comparison"].append({
                "field": "payment_date",
                "values": [pet["payment_date"]["value"], resp["payment_date"]["value"]],
                "result": "different_or_missing_payment_dates",
            })
    return out


def extra_invoice_facts(doc: dict[str, Any]) -> dict[str, Any]:
    """Extract additional invoice facts (unpaid remainder, certificate status) dynamically."""
    text = doc["text"]
    facts: dict[str, Any] = {"unpaid_amount": None, "unpaid_evidence": None,
                             "no_dues_certificate": None, "invoice_total": None}
    for s, e, sent in sentence_spans(text):
        m = re.search(rf"({AMOUNT_RE})\s+remains\s+unpaid", sent, re.I)
        if m and facts["unpaid_amount"] is None:
            facts["unpaid_amount"] = _parse_amount(m.group(1))
            facts["unpaid_evidence"] = _evidence(doc, s, e)
        if facts["invoice_total"] is None:
            m2 = re.search(rf"invoice\s+INV-\d+[-]\d+\s+for\s+({AMOUNT_RE})", sent, re.I)
            if m2:
                facts["invoice_total"] = _parse_amount(m2.group(1))
        if re.search(r"does not record a no-?dues certi(?:fi|ﬁ)cate|no no-?dues certi(?:fi|ﬁ)cate", sent, re.I):
            facts["no_dues_certificate"] = "not_recorded"
        elif re.search(r"no-?dues certi(?:fi|ﬁ)cate", sent, re.I) and facts["no_dues_certificate"] is None:
            facts["no_dues_certificate"] = "mentioned"
    return facts


def client_invoice_answer(matter_id: str, access: MatterAccess, invoice_id: str = "INV-2026-017") -> dict[str, Any]:
    """Answer the invoice question from the selected client's own documents only."""
    docs = access.documents_for_matter(matter_id)
    rows = []
    for d in docs:
        if invoice_id not in d["text"]:
            continue
        fields = extract_payment_fields(d)
        extra = extra_invoice_facts(d)
        rows.append({
            "document_id": d["document_id"],
            "version_id": d["version_id"],
            "is_current_version": d["version_id"] == access.active_version(matter_id, d["document_id"]),
            "title": d.get("title"),
            "payment_status": fields["payment_status"]["value"],
            "amount_paid": fields["amount_paid"]["display"],
            "payment_date": fields["payment_date"]["display"],
            "unpaid_remainder": f"INR {extra['unpaid_amount']:,}" if extra["unpaid_amount"] else "not stated",
            "no_dues_certificate": extra["no_dues_certificate"] or "not stated",
            "evidence": {
                "payment": fields["amount_paid"]["evidence"],
                "status": fields["payment_status"]["evidence"],
                "date": fields["payment_date"]["evidence"],
            },
        })
    return {
        "matter_id": matter_id,
        "invoice_id": invoice_id,
        "scope": f"Only documents owned by {matter_id} plus shared public law; no other client's private files.",
        "documents_owned": sorted({d["document_id"] for d in docs}),
        "rows": rows,
    }

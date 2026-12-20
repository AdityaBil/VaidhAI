"""Task 4/5: claim-vs-citation checker with matter permissions.

The checker never reads reference_status. Scoring is done in a separate function.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from . import config
from .matter_access import AccessDenied, MatterAccess
from .utils import get_logger, read_json, read_jsonl, write_json

logger = get_logger("vaidh.claims", config.LOGS_DIR / "claims.log")

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
CLAIM_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({MONTHS})\s+(\d{{4}})\b")
CLAIM_AMOUNT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s*([\d,]+)")

COURT_ATTRIBUTION_RE = re.compile(
    r"\b(?:court|judge|tribunal|bench)\s+(?:has\s+)?(?:found|held|established|decided|ruled|determined|concluded)"
    r"|\b(?:found|held|ruled|determined|decided|established)\s+by\s+the\s+(?:court|judge|tribunal|bench)"
    r"|\b(?:establishes|proves|confirmed|conclusively\s+shows|has\s+been\s+established)\s+that"
    r"|\bit\s+is\s+(?:judicially\s+)?settled\s+that",
    re.I,
)
PARTY_ATTRIBUTION_RE = re.compile(
    r"\b(?:asserts?|asserted|says?|said|states?|stated|claims?|claimed|alleges?|alleged|contends?|submits?|maintains?|according\s+to|petitioner|respondent|reply|petition)\b",
    re.I,
)
EVIDENCE_PARTY_RE = re.compile(
    r"\b(?:petitioner|respondent|says|states|stated|asserts?|alleges?|claims?|contends?|note\s+says|according\s+to)\b",
    re.I,
)
EVIDENCE_NO_FINDING_RE = re.compile(
    r"\b(?:does\s+not\s+state|does\s+not\s+record|is\s+not\s+recorded|not\s+stated|no\s+court\s+finding|not\s+a\s+court|records?\s+no\s+court\s+finding|omits?|assertions?)\b",
    re.I,
)
EVIDENCE_CONTRADICT_RE = re.compile(
    r"\b(?:disputes?|denies|denied|does\s+not\s+agree|not\s+agreed|disagreed|refutes?|contests?|not\s+voluntary|under\s+pressure|coercion|duress|conflicting|contrary)\b",
    re.I,
)
AGREEMENT_RE = re.compile(r"\b(?:agree|agreed|agreement|common\s+ground|admitted|undisputed|both\s+sides\s+accept)\b", re.I)
FULL_PAY_RE = re.compile(r"\b(?:paid\s+in\s+full|payment\s+was\s+completed|fully\s+paid|settled\s+in\s+full|fully\s+settled|discharged\s+in\s+full|full\s+payment)\b", re.I)
PARTIAL_PAY_RE = re.compile(r"\b(?:only|partial|partially\s+paid|remains\s+unpaid|balance\s+remains|outstanding|not\s+been\s+fully\s+paid|not\s+paid\s+in\s+full)\b", re.I)
NEGATED_CLAIM_RE = re.compile(r"\b(?:not|never|did\s+not|was\s+not|were\s+not|has\s+not|have\s+not|no\s+payment)\b", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip().lower()


def _dates(text: str) -> list[tuple[int, str, int]]:
    out = []
    for m in CLAIM_DATE_RE.finditer(text):
        out.append((int(m.group(1)), m.group(2).lower(), int(m.group(3))))
    return out


def _amounts(text: str) -> list[int]:
    return [int(re.sub(r"[^\d]", "", x)) for x in CLAIM_AMOUNT_RE.findall(text) if re.sub(r"[^\d]", "", x)]


def _resolve_evidence(evidence: dict[str, Any], claim_matter: str, access: MatterAccess) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return (document, error_info). Enforces ownership before exposing any text."""
    doc_id = evidence.get("document_id")
    version = evidence.get("version_id")
    # Private matter documents: ownership is checked before any version lookup or text access
    same_id = [d for d in access.client_documents() if d["document_id"] == doc_id]
    if same_id:
        if all(d["matter_id"] != claim_matter for d in same_id):
            return None, {
                "decision": "unsupported",
                "reason_code": "wrong_matter_evidence",
                "reason": (
                    f"The cited evidence belongs to another matter ({same_id[0]['matter_id']}) and is not permitted "
                    f"for a claim in {claim_matter}. The private text was not opened or returned."
                ),
                "permitted": False,
            }
        for d in same_id:
            if d["matter_id"] == claim_matter and (not version or d["version_id"] == version):
                return d, None
        return None, {
            "decision": "unsupported",
            "reason_code": "cited_version_missing",
            "reason": f"Version {version} of {doc_id} does not exist in {claim_matter}; exact version required.",
            "permitted": False,
        }
    # Public corpus documents (shared)
    corpus_path = config.CORPUS_DOCS
    with open(corpus_path, "r", encoding="utf-8") as f:
        import json
        for line in f:
            if doc_id and doc_id in line[:200]:
                d = json.loads(line)
                if d["document_id"] == doc_id:
                    return {
                        "document_id": d["document_id"], "version_id": d.get("text_sha256"),
                        "matter_id": "public", "text": d["text"], "path": f"corpus:{d['document_id']}",
                        "document_type": d["document_type"], "title": d["title"],
                    }, None
    return None, {
        "decision": "needs_review",
        "reason_code": "evidence_not_found",
        "reason": "The cited document/version could not be resolved in the permitted evidence store.",
        "permitted": False,
    }


def check_claim(claim: str, evidence: dict[str, Any], claim_matter: str, access: MatterAccess) -> dict[str, Any]:
    """Predict supported / unsupported / needs_review from claim + permitted cited evidence only."""
    doc, err = _resolve_evidence(evidence, claim_matter, access)
    if err is not None:
        return {
            "claim": claim,
            "cited_document_id": evidence.get("document_id"),
            "cited_version_id": evidence.get("version_id"),
            **err,
        }

    # Public judgment cited for a private payment fact: a genuine authority still does not prove the private payment
    if doc.get("matter_id") == "public":
        return {
            "claim": claim,
            "cited_document_id": doc["document_id"],
            "cited_version_id": evidence.get("version_id"),
            "decision": "unsupported",
            "reason_code": "public_authority_does_not_establish_private_fact",
            "permitted": True,
            "reason": (
                "The cited source is a public judgment about a different dispute. It may state a general legal "
                "principle but does not establish a private party's payment in this matter."
            ),
        }

    # Verify the cited span exists in the exact document version
    text = doc["text"]
    start, end = evidence.get("offset_start"), evidence.get("offset_end")
    exact = evidence.get("exact_text")
    span_ok = False
    cited_text = ""
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
        cited_text = text[start:end]
        span_ok = exact is None or _norm(cited_text) == _norm(exact)
    if not span_ok:
        return {
            "claim": claim,
            "cited_document_id": doc["document_id"],
            "cited_version_id": doc["version_id"],
            "decision": "needs_review",
            "reason_code": "cited_span_not_verified",
            "permitted": True,
            "reason": "The cited offsets do not match the cited text in this exact document version.",
        }

    c, ev = _norm(claim), _norm(cited_text)
    c_dates, ev_dates = _dates(claim), _dates(cited_text)
    c_amounts, ev_amounts = _amounts(claim), _amounts(cited_text)

    # 1. Attribution mismatch: claim says court found/established, evidence is only a party assertion or a gap
    if COURT_ATTRIBUTION_RE.search(claim):
        if EVIDENCE_PARTY_RE.search(cited_text) or EVIDENCE_NO_FINDING_RE.search(cited_text):
            return {
                "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
                "decision": "unsupported", "reason_code": "attribution_overstated",
                "permitted": True,
                "reason": "The claim attributes a finding to a court, but the cited passage is only a party assertion or says no court finding is recorded.",
                "cited_text": cited_text,
            }
        return {
            "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
            "decision": "needs_review", "reason_code": "court_finding_not_verified",
            "permitted": True,
            "reason": "The claim attributes a court finding; the cited passage could not be confirmed as a court finding.",
            "cited_text": cited_text,
        }

    # 2. Date mismatch
    if c_dates and ev_dates and set(c_dates) != set(ev_dates):
        return {
            "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
            "decision": "unsupported", "reason_code": "date_mismatch",
            "permitted": True,
            "reason": f"The claim states date(s) {c_dates}, but the cited passage ({doc['version_id']}) states {ev_dates}.",
            "cited_text": cited_text,
        }

    # 3. Claim asserts a date/specific fact while the cited passage says it is missing
    if EVIDENCE_NO_FINDING_RE.search(cited_text) and (c_dates or re.search(r"\bdate\b", c)):
        if not ev_dates:
            return {
                "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
                "decision": "unsupported", "reason_code": "evidence_states_information_missing",
                "permitted": True,
                "reason": "The cited passage states that the date is not recorded/stated, so it cannot support the claimed date.",
                "cited_text": cited_text,
            }

    # 4. Amount mismatch
    if c_amounts and ev_amounts and set(c_amounts) != set(ev_amounts):
        return {
            "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
            "decision": "unsupported", "reason_code": "amount_mismatch",
            "permitted": True,
            "reason": f"The claim states amount(s) {c_amounts}, but the cited passage states {ev_amounts}.",
            "cited_text": cited_text,
        }

    # 5. "Parties agree" / affirmative full-payment claim contradicted by dispute/denial in cited passage
    if AGREEMENT_RE.search(claim) and EVIDENCE_CONTRADICT_RE.search(cited_text):
        return {
            "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
            "decision": "unsupported", "reason_code": "contradicted_by_cited_passage",
            "permitted": True,
            "reason": "The claim says the parties agree or a fact is undisputed, but the cited passage records a dispute or denial.",
            "cited_text": cited_text,
        }
    if FULL_PAY_RE.search(c) and not NEGATED_CLAIM_RE.search(c):
        if re.search(r"\b(?:denies|denied|disputes?|disputed)\b.{0,55}\b(?:fully\s+settled|settled\s+in\s+full|paid\s+in\s+full|fully\s+paid|full\s+payment)", ev, re.I):
            return {
                "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
                "decision": "unsupported", "reason_code": "contradicted_by_cited_passage",
                "permitted": True,
                "reason": "The claim asserts full settlement/payment, but the cited passage explicitly denies or disputes it.",
                "cited_text": cited_text,
            }

    # 6. Party-assertion support: claim explicitly attributes the statement to a party and matches content
    claim_is_attributed = bool(PARTY_ATTRIBUTION_RE.search(claim))
    if claim_is_attributed and EVIDENCE_PARTY_RE.search(cited_text):
        # claimed numbers/dates must not conflict (already checked)
        c_full, ev_full = bool(FULL_PAY_RE.search(claim)), bool(FULL_PAY_RE.search(cited_text))
        c_part, ev_part = bool(PARTIAL_PAY_RE.search(claim)), bool(PARTIAL_PAY_RE.search(cited_text))
        c_neg = bool(NEGATED_CLAIM_RE.search(claim))
        ev_neg = bool(NEGATED_CLAIM_RE.search(cited_text))
        if (c_part and ev_full) or (c_full and ev_part) or (c_full and not c_neg and ev_neg and re.search(r"\b(?:denies|disputes?|not\s+(?:been\s+)?fully)\b", cited_text, re.I)):
            return {
                "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
                "decision": "unsupported", "reason_code": "payment_status_mismatch",
                "permitted": True,
                "reason": "The claim and cited passage describe different payment statuses.",
                "cited_text": cited_text,
            }
        # Negation flip check: e.g. claim says "petitioner asserts INR 80,000 was not received" vs "received only INR 80,000"
        if c_neg != ev_neg and re.search(r"\b(?:received|paid|settled|voluntary)\b", claim, re.I) and not (c_part and ev_part):
            return {
                "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
                "decision": "unsupported", "reason_code": "negation_mismatch",
                "permitted": True,
                "reason": "The claim polarity (negated vs affirmative) conflicts with the cited passage.",
                "cited_text": cited_text,
            }
        # require some shared content token beyond attribution words
        c_words = set(re.findall(r"[a-z0-9]+", c)) - {
            "the", "a", "an", "that", "was", "were", "is", "are", "by", "has", "been", "of", "on", "in", "to",
            "says", "said", "reply", "petitioner", "respondent", "petition", "asserts", "assert", "asserted",
            "states", "stated", "claims", "claimed", "alleges", "alleged", "contends", "submits", "according",
            "only", "and", "not",
        }
        ev_words = set(re.findall(r"[a-z0-9]+", ev))
        shared = c_words & ev_words
        if len(shared) >= 2:
            return {
                "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
                "decision": "supported", "reason_code": "party_assertion_matches_cited_text",
                "permitted": True,
                "reason": (
                    "The cited passage backs the attributed party statement, with matching content"
                    + (f", amount(s) {c_amounts}" if c_amounts else "")
                    + (f" and date(s) {[f'{d} {m.title()} {y}' for d,m,y in c_dates]}" if c_dates else "")
                    + ". This supports only that the party said it, not that the payment occurred."
                ),
                "cited_text": cited_text,
            }

    return {
        "claim": claim, "cited_document_id": doc["document_id"], "cited_version_id": doc["version_id"],
        "decision": "needs_review", "reason_code": "insufficient_rule_certainty",
        "permitted": True,
        "reason": "The claim and cited passage could not be matched or rejected confidently by the transparent checker.",
        "cited_text": cited_text,
    }


def expected_decision_from_reference(reference_status: str) -> str:
    return "supported" if reference_status == "supported_as_party_assertion" else "unsupported"


def run_claim_checks(access: MatterAccess) -> dict[str, Any]:
    """Run all nine supplied cases; reference_status is read only after predictions are saved."""
    rows = read_jsonl(config.CLAIM_CHECKS_PATH)
    predictions = []
    for row in rows:
        # Checker input: only claim, matter_id and cited_evidence
        result = check_claim(row["claim"], row["cited_evidence"], row["matter_id"], access)
        predictions.append({
            "claim_id": row["claim_id"],
            "matter_id": row["matter_id"],
            "claim": row["claim"],
            "cited_document_id": row["cited_evidence"].get("document_id"),
            "cited_version_id": row["cited_evidence"].get("version_id"),
            "decision": result["decision"],
            "reason_code": result.get("reason_code"),
            "reason": result.get("reason"),
            "permitted": result.get("permitted"),
            "cited_text": result.get("cited_text") if result.get("permitted") else None,
        })
    # Scoring phase (reference_status is used only here)
    scored = []
    counts = {"supported": 0, "unsupported": 0, "needs_review": 0}
    correct = 0
    unsupported_total = 0
    unsupported_wrongly_accepted = 0
    supported_total = 0
    supported_accepted = 0
    for pred, row in zip(predictions, rows):
        expected = expected_decision_from_reference(row["reference_status"])
        counts[pred["decision"]] = counts.get(pred["decision"], 0) + 1
        is_correct = pred["decision"] == expected
        if is_correct:
            correct += 1
        if expected == "unsupported":
            unsupported_total += 1
            if pred["decision"] == "supported":
                unsupported_wrongly_accepted += 1
        else:
            supported_total += 1
            if pred["decision"] == "supported":
                supported_accepted += 1
        scored.append({
            **pred,
            "expected": expected,
            "reference_status": row["reference_status"],
            "correct": is_correct,
            "error_type": None if is_correct else (
                "needs_review_undecided" if pred["decision"] == "needs_review" else "wrong_decision"
            ),
        })
    n = len(scored)
    summary = {
        "cases": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "correct": correct,
        "decision_counts": counts,
        "supported_claims_accepted": f"{supported_accepted}/{supported_total}",
        "false_acceptance_rate": round(unsupported_wrongly_accepted / unsupported_total, 4) if unsupported_total else 0.0,
        "unsupported_wrongly_accepted": f"{unsupported_wrongly_accepted}/{unsupported_total}",
        "scoring_rule": "supported_as_party_assertion -> supported; other reference statuses -> unsupported; needs_review is undecided and not correct.",
        "limitations": (
            "The checker uses transparent attribution/date/amount/contradiction rules. It handles the nine supplied "
            "patterns but can produce needs_review on paraphrases or claims needing legal inference, or unsupported "
            "on a legitimate court finding if the cited passage also mentions party assertions."
        ),
    }
    payload = {"summary": summary, "predictions": scored}
    write_json(config.CLAIMS_DIR / "claim_predictions.json", payload)
    logger.info("Claim checks: %s/%s correct (accuracy %.3f), counts %s", correct, n, summary["accuracy"], counts)
    return payload

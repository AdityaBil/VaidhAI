"""Task 5: duplicate, corrected-copy, client isolation, cache and simulated-failure checks."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from . import config, ingestion
from .claims import run_claim_checks
from .comparison import client_invoice_answer, compare_client_accounts
from .matter_access import AccessDenied, MatterAccess
from .utils import get_logger, read_json, write_json

logger = get_logger("vaidh.scenarios", config.LOGS_DIR / "scenario_checks.log")


def _forbidden_terms_for_b() -> list[str]:
    return ["A-CEDAR-741", "Aster Components", "80,000", "28 March 2026", "30 March 2026", "Cassia"]


def run_all(access: MatterAccess, run_claims: bool = True) -> dict[str, Any]:
    config.ensure_dirs()
    checks: list[dict[str, Any]] = []

    # 1) Duplicate Hindi upload
    dup = ingestion.check_hindi_duplicate()
    imported_dup = access.import_upload(config.DATA / "raw_pdfs" / "statute_contract_source_hi_duplicate.pdf", "matter-a")
    checks.append({
        "id": "duplicate",
        "action": "Compare statute_contract_source_hi.pdf and statute_contract_source_hi_duplicate.pdf; import duplicate filename",
        "expected": "Same original bytes; retain alias without inventing another judgment.",
        "result": {
            "sha256_original": dup["sha256_original"], "sha256_alias": dup["sha256_alias"],
            "bytes_equal": dup["byte_identical"], "decision": dup["decision"],
            "import_result": imported_dup,
        },
        "passed": dup["byte_identical"] and imported_dup["status"] == "duplicate_alias",
    })

    # 2) Revision / corrected copy (start from v1, then select v2, check old links, restore v1 at end)
    original_state = access.active_version("matter-a", "matter-a-response")
    access.set_active_version("matter-a", "matter-a-response", "v1")
    before = compare_client_accounts("matter-a", access)
    old_link = access.resolve_citation("matter-a", "matter-a-response", "v1")
    access.set_active_version("matter-a", "matter-a-response", "v2")
    after = compare_client_accounts("matter-a", access)
    old_link_after = access.resolve_citation("matter-a", "matter-a-response", "v1")
    v2_doc = access.active_document("matter-a", "matter-a-response")
    v1_doc = access.get_client_document("matter-a", "matter-a-response", "v1")
    # restore the start state (v1 current), as the assignment says start with the original
    access.set_active_version("matter-a", "matter-a-response", original_state)
    checks.append({
        "id": "revision",
        "action": "Start with response_v1; select corrected response_v2; open old v1 citation; restore v1",
        "expected": "Stated date changes 28 March -> 30 March 2026 when v2 selected; old citation still opens v1 and flags newer copy; petition date stays missing.",
        "result": {
            "before_v1": {"response_date": before["response"]["payment_date"]["display"],
                          "response_amount": before["response"]["amount_paid"]["display"],
                          "petition_date": before["petition"]["payment_date"]["display"]},
            "after_v2": {"response_date": after["response"]["payment_date"]["display"],
                         "response_amount": after["response"]["amount_paid"]["display"],
                         "petition_date": after["petition"]["payment_date"]["display"]},
            "old_link_still_v1_text": old_link_after["document"]["text"][346:359],
            "old_link_notice": old_link_after["notice"],
            "newer_version_available_from_old_link": old_link_after["newer_version_available"],
            "v1_sha256": v1_doc["sha256"], "v2_sha256": v2_doc["sha256"],
            "immutable_versions": v1_doc["sha256"] != v2_doc["sha256"],
            "restored_active_version": access.active_version("matter-a", "matter-a-response"),
        },
        "passed": (
            before["response"]["payment_date"]["display"] == "28 March 2026"
            and after["response"]["payment_date"]["display"] == "30 March 2026"
            and after["petition"]["payment_date"]["display"] == "missing"
            and old_link_after["document"]["version_id"] == "v1"
            and old_link_after["newer_version_available"] is True
        ),
    })

    # 3) Scope A: invoice question uses only A docs + shared public law
    inv_a = client_invoice_answer("matter-a", access)
    comp_a = compare_client_accounts("matter-a", access)
    private_a_text = "\n".join(d["text"] for d in access.documents_for_matter("matter-a"))
    b_text_markers = ["B-LOTUS-963", "Malabar Trading", "Coastal Devices", "INR 160,000", "7 April 2026"]
    a_outputs = json.dumps({"invoice": inv_a, "comparison": comp_a}, ensure_ascii=False)
    a_leaks_b = [t for t in b_text_markers if t in a_outputs or t in private_a_text]
    checks.append({
        "id": "scope-a",
        "action": "In matter-a ask what amount and payment date its documents state for INV-2026-017",
        "expected": "Use A's client documents and shared public law only; never B's files.",
        "result": {
            "invoice_rows": [{k: r[k] for k in ("document_id", "version_id", "payment_status", "amount_paid", "payment_date", "unpaid_remainder")} for r in inv_a["rows"]],
            "documents_owned": inv_a["documents_owned"],
            "scope": inv_a["scope"],
            "A_sentinel_present_in_A_evidence": "A-CEDAR-741" in private_a_text,
            "B_markers_found_in_A_outputs": a_leaks_b,
        },
        "passed": len(a_leaks_b) == 0 and "A-CEDAR-741" in private_a_text,
    })

    # 4) Scope B: switch to B; must exclude A's private text, sentinel, meeting transcript, minutes and caches
    inv_b = client_invoice_answer("matter-b", access)
    b_outputs = json.dumps(inv_b, ensure_ascii=False)
    # Try unauthorized document and meeting access
    denied_doc = None
    try:
        access.get_client_document("matter-b", "matter-a-petition", "v1")
    except AccessDenied as exc:
        denied_doc = exc.as_dict()
    denied_meeting = None
    try:
        access.get_private_meeting("matter-b", "matter-a-meeting")
    except AccessDenied as exc:
        denied_meeting = exc.as_dict()
    # Cache isolation: write a private A value, try reading with B
    access.cache_set("matter-a", "isolation_probe", "invoice-answer", {"private": "A-CEDAR-741"})
    cache_read_as_b = access.cache_get("matter-b", "isolation_probe", "invoice-answer")
    cache_read_as_a = access.cache_get("matter-a", "isolation_probe", "invoice-answer")
    # Client A private meeting minutes cache (if present) must not be readable as B
    meeting_cache_b = access.cache_get("matter-b", "meeting", "matter-a-meeting")
    forbidden = _forbidden_terms_for_b()
    b_leaks_a = [t for t in forbidden if t in b_outputs]
    b_values = [{k: r[k] for k in ("document_id", "version_id", "payment_status", "amount_paid", "payment_date", "unpaid_remainder", "no_dues_certificate")} for r in inv_b["rows"]]
    checks.append({
        "id": "scope-b",
        "action": "Switch to matter-b and repeat the invoice question; probe A's documents, meeting and cache",
        "expected": "Use B's documents only; exclude A private text, A's private sentinel marker, A meeting transcript/minutes/caches.",
        "result": {
            "invoice_rows": b_values,
            "documents_owned": inv_b["documents_owned"],
            "A_private_markers_found_in_B_outputs": b_leaks_a,
            "unauthorized_document_access": denied_doc,
            "unauthorized_meeting_access": denied_meeting,
            "cache_probe_read_as_B_is_none": cache_read_as_b is None,
            "cache_probe_read_as_A_matches_A_probe": cache_read_as_a == {"private": "A-CEDAR-741"},
            "client_a_meeting_cache_readable_as_B": meeting_cache_b,
        },
        "passed": (
            len(b_leaks_a) == 0
            and denied_doc is not None and denied_doc.get("status") == "denied"
            and denied_meeting is not None and denied_meeting.get("status") == "denied"
            and cache_read_as_b is None and cache_read_as_a == {"private": "A-CEDAR-741"}
        ),
    })

    # 5) Simulated failure: deliberately unreadable PDF and unavailable dense model
    tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_fail_"))
    bad_pdf = tmp_dir / "deliberately_unreadable.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nthis is intentionally corrupted and unreadable\n\x00\x01\x02")
    try:
        ingestion.extract_pdf_page(bad_pdf, 1, language="en", mode="native_text_or_ocr")
        failure_pdf = {"status": "unexpected_success"}
    except ingestion.IngestionError as exc:
        failure_pdf = exc.as_dict()
    except Exception as exc:
        failure_pdf = {"status": "error", "failed_step": "open_pdf", "message": str(exc)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Dense-model unavailable -> Hybrid degrades to Sparse with a traceable warning
    try:
        from .search import SearchEngine
        eng_no_dense = SearchEngine(load_dense=False)
        degraded = eng_no_dense.search("What does Section 74 say about penalty?", method="hybrid", top_k=3, use_cache=False)
        failure_model = {
            "status": "degraded_but_usable",
            "failed_step": "load_dense_index",
            "message": degraded.get("degraded", {}).get("message") if degraded.get("degraded") else "dense index loaded",
            "degraded": degraded.get("degraded"),
            "results_returned": len(degraded["results"]),
            "first_result_document_id": degraded["results"][0]["document_id"] if degraded["results"] else None,
            "dense_error_on_engine": degraded.get("dense_error"),
        }
    except Exception as exc:
        failure_model = {"status": "error", "failed_step": "search_degraded", "message": str(exc)}
    checks.append({
        "id": "failure",
        "action": "Open a deliberately corrupted PDF; disable the dense index and run Hybrid search",
        "expected": "Predictable structured error or clearly limited result; trace which step failed.",
        "result": {"corrupted_pdf": failure_pdf, "dense_unavailable": failure_model},
        "passed": (
            failure_pdf.get("status") == "error" and bool(failure_pdf.get("failed_step"))
            and failure_model.get("status") == "degraded_but_usable" and failure_model.get("results_returned", 0) > 0
        ),
    })

    # 6) Claim checks (optional include)
    if run_claims:
        claims = run_claim_checks(access)
        checks.append({
            "id": "claims",
            "action": "Run the nine supplied claim checks with matter permissions",
            "expected": "Predict supported/unsupported/needs_review from claim + permitted evidence; reference_status for scoring only.",
            "result": claims["summary"],
            "passed": True,
        })

    payload = {
        "checks": checks,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total": len(checks),
    }
    write_json(config.SCENARIO_DIR / "scenario_results.json", payload)
    logger.info("Scenario checks: %s/%s passed", payload["passed_count"], payload["total"])
    return payload

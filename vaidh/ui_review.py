"""Client review, dynamic comparison, claims, meetings/minutes, isolation, failure and performance."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from . import config, ingestion
from .claims import run_claim_checks
from .comparison import client_invoice_answer, compare_client_accounts
from .matter_access import AccessDenied
from .meeting_model import load_predictor, saved_model_fingerprint
from .minutes import client_a_row, generate_minutes, render_minutes_markdown
from .scenario_checks import run_all as run_scenarios
from .search import DenseUnavailable, SearchEngine
from .ui_common import load_json, section_header


def _ev_block(ev: dict | None, label: str, key: str) -> None:
    if not ev:
        st.caption(f"{label}: no evidence span recorded.")
        return
    with st.expander(f"{label} — open source ({ev.get('document_id')} {ev.get('version_id')}, page {ev.get('page')}, offsets {ev.get('offset_start')}–{ev.get('offset_end')})"):
        st.write(f"File: `{ev.get('source_file')}` | representation: {ev.get('offset_representation')}")
        st.code(ev.get("exact_text", ""))


def render(access, client: str, engine) -> None:
    section_header(
        f"Client Evidence Review — {CLIENTS_LABEL(client)}",
        "Dynamic payment comparison, versioned citations, claim checks, meeting-role minutes, isolation & performance.",
        badge="Tasks 4–5",
    )
    try:
        comp = compare_client_accounts(client, access)
    except AccessDenied as exc:
        st.error(exc.message)
        return
    docs = access.documents_for_matter(client)

    st.markdown("### Side-by-side payment accounts (extracted dynamically from the selected documents)")
    active_ver = access.active_version(client, "matter-a-response") if client == "matter-a" else access.active_version(client, "matter-b-response")
    cols = st.columns(2)
    if client == "matter-a":
        columns = [("Petition", comp["petition"]), (f"Reply (current: {active_ver})", comp["response"])]
    else:
        note = next((d for d in docs if d["document_id"] == "matter-b-note"), None)
        from .comparison import extract_payment_fields
        columns = [("Client B private note", extract_payment_fields(note) if note else None), ("Client B response", comp["response"])]
    for col, (title, fields) in zip(cols, columns):
        with col:
            st.markdown(f"**{title}**")
            if not fields:
                st.info("No such document exists in this matter folder (the petition is Client A evidence only).")
                continue
            st.write(f"Source: `{fields['source_file']}` | version {fields['version_id']} | {fields['document_id']}")
            st.write(f"- **Payment status:** `{fields['payment_status']['value']}` — *{fields['payment_status']['assertion_label']}*")
            st.write(f"- **Amount received/paid:** `{fields['amount_paid']['display']}` — *{fields['amount_paid']['assertion_label']}*")
            st.write(f"- **Date of that payment:** `{fields['payment_date']['display']}` — {fields['payment_date']['note']}")
            _ev_block(fields["payment_status"]["evidence"], f"Open evidence: payment status ({title})", f"ps_{title}")
            _ev_block(fields["amount_paid"]["evidence"], f"Open evidence: amount ({title})", f"am_{title}")
            _ev_block(fields["payment_date"]["evidence"], f"Open evidence: payment date / missing statement ({title})", f"dt_{title}")
    if comp["comparison"]:
        st.warning("Disagreement flagged: " + "; ".join(f"{c['field']} → {c['result']} (values {c['values']})" for c in comp["comparison"]))
    st.caption(comp["disclaimer"])

    if client == "matter-a":
        st.markdown("### Old citation check (always opens response v1)")
        old = access.resolve_citation("matter-a", "matter-a-response", "v1")
        st.info(old["notice"])
        doc_v1 = old["document"]
        st.write(f"v1 payment sentence at offsets 307–360: “{doc_v1['text'][307:360]}” (version {doc_v1['version_id']}, sha256 `{doc_v1['sha256'][:16]}…`)")
        st.write(f"Current selected version: **{old['current_active_version']}**; newer version available: **{old['newer_version_available']}**")

    st.markdown("### Invoice question — answer from the selected client's own documents + shared public law")
    inv = client_invoice_answer(client, access)
    st.caption(f"Scope: {inv['scope']} | Documents owned by this matter: {inv['documents_owned']}")
    rows = []
    for r in inv["rows"]:
        rows.append({"document_id": r["document_id"], "version": r["version_id"], "is_current": r["is_current_version"],
                     "payment_status": r["payment_status"], "amount_paid": r["amount_paid"], "payment_date": r["payment_date"],
                     "unpaid_remainder": r["unpaid_remainder"], "no_dues_certificate": r["no_dues_certificate"]})
    st.dataframe(rows, use_container_width=True, hide_index=True)
    for r in inv["rows"]:
        with st.expander(f"Evidence from {r['document_id']} {r['version_id']}"):
            st.json(r["evidence"])
    if client == "matter-b":
        joined = " ".join(str(x) for x in rows) + str(inv["scope"])
        st.success("Isolation check: " + ("Client A private markers are absent from this Client B answer." if "A-CEDAR-741" not in joined and "Aster" not in joined else "WARNING: Client A marker found!"))

    st.divider()
    st.markdown("### Claim checks C01–C09 (claim + permitted cited evidence only)")
    claims = load_json(config.CLAIMS_DIR / "claim_predictions.json", "Claim predictions", "python scripts/07_evaluate_review.py")
    if claims:
        s = claims["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy (needs-review not correct)", f"{s['accuracy']:.3f} ({s['correct']}/{s['cases']})")
        c2.metric("Decision counts", str(s["decision_counts"]))
        c3.metric("False acceptance rate", f"{s['false_acceptance_rate']:.3f} ({s['unsupported_wrongly_accepted']})")
        c4.metric("Supported accepted", s["supported_claims_accepted"])
        if client == "matter-a":
            rows = [{k: p.get(k) for k in ("claim_id", "matter_id", "claim", "cited_document_id", "cited_version_id", "decision", "expected", "correct", "reason_code", "reason")} for p in claims["predictions"]]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            with st.expander("C03/C04 counterfactual and C07 wrong-matter detail"):
                for cid in ("C03", "C04", "C07"):
                    p = next(x for x in claims["predictions"] if x["claim_id"] == cid)
                    st.markdown(f"**{cid}** — claim: {p['claim']}")
                    st.write(f"cited: {p['cited_document_id']} {p['cited_version_id']} | decision: **{p['decision']}** | reason: {p['reason']}")
                    if p.get("cited_text"):
                        st.code(p["cited_text"])
                    else:
                        st.write("Private cited text not opened or returned (permission denied before access).")
        else:
            rows = [{k: p.get(k) for k in ("claim_id", "decision", "expected", "correct", "reason_code")} for p in claims["predictions"]]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.info("Claim text and cited evidence are hidden in matter-b: these supplied evaluation claims cite Client A documents. "
                    "The wrong-matter claim (C07) is rejected before any Client A or Client B private text is opened or returned.")
        st.caption(s["scoring_rule"])
        st.info("Limitation: " + s["limitations"])
        if st.button("Re-run claim checks", key="rerun_claims"):
            run_claim_checks(access)
            st.rerun()

    st.divider()
    st.markdown("### Legal meeting understanding — Client A predicted roles and minutes (private to matter-a)")
    if client != "matter-a":
        denied = None
        try:
            access.get_private_meeting("matter-b", "matter-a-meeting")
        except AccessDenied as exc:
            denied = exc.message
        st.warning("Client A's meeting transcript, predicted roles, generated minutes and cached outputs are private Client A evidence. "
                   "They are not loaded or shown in Client B." + (f" Access check: {denied}" if denied else ""))
    else:
        payload = load_json(config.MEETING_DIR / "client_a_predictions.json", "Client A meeting predictions/minutes", "python scripts/07_evaluate_review.py")
        if payload is None:
            if st.button("Generate Client A predictions and minutes now", key="gen_client_a"):
                try:
                    model, tok = load_predictor()
                    row = client_a_row()
                    preds = __import__("vaidh.meeting_model", fromlist=["predict_meeting_row"]).predict_meeting_row(row, model, tok)
                    minutes = generate_minutes(row, preds)
                    payload = {"meeting_id": row["meeting_id"], "matter_id": "matter-a", "source_file": row["source_file"],
                               "span_count": len(preds), "predictions": preds, "minutes": minutes,
                               "minutes_markdown": render_minutes_markdown(minutes)}
                    access.cache_set("matter-a", "meeting", "matter-a-meeting", payload,
                                     versions={"matter-a-meeting": row["source_sha256"], "meeting_model": saved_model_fingerprint()})
                    st.rerun()
                except Exception as exc:
                    st.error(f"Meeting model step failed: {type(exc).__name__} — {exc}. Run `python scripts/06_train_meeting_model.py` first.")
        if payload:
            st.write(f"Meeting `{payload['meeting_id']}` from `{payload['source_file']}` — generated from **predicted** roles of the saved fine-tuned model ({payload['span_count']} spans).")
            preds = payload["predictions"]
            df = pd.DataFrame([{"span_id": p["span_id"], "turn": p["turn_id"], "speaker": p["speaker"], "predicted_role": p["role"],
                                "confidence": p["confidence"], "reference_role": p.get("reference_role_if_any"),
                                "offsets": f"{p['offset_start']}–{p['offset_end']}", "text": p["text"]} for p in preds])
            st.dataframe(df, use_container_width=True, hide_index=True)
            sections = payload["minutes"]["sections"]
            st.markdown("#### Generated minutes (source-linked; missing values preserved)")
            st.caption(payload["minutes"]["disclaimer"])
            for key, title in [("decisions", "Decisions (accepted / not agreed / deferred)"), ("actions", "Actions"),
                               ("suggestions", "Tentative suggestions"), ("statements", "Statements, document status, legal points"),
                               ("open_questions", "Open questions"), ("risks", "Risks"), ("deadlines", "Deadlines"),
                               ("scheduled_events", "Scheduled events")]:
                items = sections.get(key, [])
                if not items:
                    continue
                st.markdown(f"**{title}**")
                for it in items:
                    extra = ""
                    if key == "actions":
                        extra = f" — assignee: **{it['assignee']}**; deadline: **{it['deadline']}**; status: {it['status']}"
                    elif key == "suggestions":
                        extra = f" — status: **{it['status']}**"
                    st.write(f"- {it.get('speaker')} (turn {it.get('turn_id')}, span {it.get('span_id')}, conf {it.get('confidence')}){extra}: “{it.get('quote')}”")
                    with st.expander(f"Open source {it.get('span_id')} (offsets {it.get('offset_start')}–{it.get('offset_end')})"):
                        st.write(f"Transcript: `{payload['source_file']}` | predicted role: {it.get('predicted_role')} | offsets {it.get('offset_start')}–{it.get('offset_end')}")
                        if it.get("related_decision"):
                            st.json(it["related_decision"])
            with st.expander("Minutes markdown"):
                st.code(payload["minutes_markdown"])
        st.caption("Other meetings are assessment examples, not Client A/B evidence. Evaluation metrics below are aggregate over the 10 public_eval meetings.")

    meeting_eval = load_json(config.MEETING_DIR / "evaluation.json", "Meeting model evaluation", "python scripts/06_train_meeting_model.py")
    if meeting_eval:
        with st.expander("Meeting-role model: initial vs fine-tuned on the same 10 public_eval meetings"):
            st.json({"initial_baseline": meeting_eval["initial_baseline"]["explanation"],
                     "dataset": meeting_eval["dataset"], "selected_config": meeting_eval["fine_tuned"]["selected_config"]})
            rows = [{"model": "initial (untrained 12-label head)", "macro-F1": meeting_eval["initial_baseline"]["public_eval"]["macro_f1"],
                     "micro/accuracy": meeting_eval["initial_baseline"]["public_eval"]["micro_f1"],
                     "dev macro-F1": meeting_eval["initial_baseline"]["dev"]["macro_f1"]},
                    {"model": "fine-tuned (tuned on dev)", "macro-F1": meeting_eval["fine_tuned"]["public_eval"]["macro_f1"],
                     "micro/accuracy": meeting_eval["fine_tuned"]["public_eval"]["micro_f1"],
                     "dev macro-F1": meeting_eval["fine_tuned"]["dev"]["macro_f1"]}]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            per = []
            for a, b in zip(meeting_eval["initial_baseline"]["public_eval"]["per_class"], meeting_eval["fine_tuned"]["public_eval"]["per_class"]):
                per.append({"role": b["role"], "ref_count": b["reference_count"],
                            "init_precision": a["precision"], "init_recall": a["recall"], "init_f1": a["f1"],
                            "ft_precision": b["precision"], "ft_recall": b["recall"], "ft_f1": b["f1"]})
            st.dataframe(per, use_container_width=True, hide_index=True)
            st.caption("Macro-F1 averages the 12 role F1 scores equally; undefined F1 uses 0. " + " ".join(meeting_eval["limitations"]))

    st.divider()
    st.markdown("### Dependability: scenario checks, simulated failure and measurements")
    scen = load_json(config.SCENARIO_DIR / "scenario_results.json", "Scenario check results", "python scripts/07_evaluate_review.py")
    if scen:
        c1, c2 = st.columns([1, 3])
        c1.metric("Scenario checks passed", f"{scen['passed_count']}/{scen['total']}")
        c2.dataframe([{"id": c["id"], "passed": c["passed"], "action": c["action"]} for c in scen["checks"]],
                     use_container_width=True, hide_index=True)
        private_owner = {"revision": "matter-a", "scope-a": "matter-a", "scope-b": "matter-b"}
        for c in scen["checks"]:
            with st.expander(f"Scenario `{c['id']}` — {'PASS' if c['passed'] else 'FAIL'}"):
                owner = private_owner.get(c["id"])
                if owner and owner != client:
                    st.caption(f"Action, expected result and output hidden: this check uses {owner} private documents or cache entries. The pass/fail outcome is shown above.")
                else:
                    st.write("**Action:**", c["action"].replace("A-CEDAR-741", "A's private sentinel"))
                    st.write("**Expected:**", c["expected"].replace("A-CEDAR-741", "A's private sentinel"))
                    st.json(c["result"])
    if st.button("Run all scenario checks now (duplicate, revision, scope A/B, failure)", key="run_scen_btn"):
        try:
            run_scenarios(access, run_claims=False)
            st.rerun()
        except Exception as exc:
            st.error(f"Scenario check step failed: {type(exc).__name__} — {exc}")

    if st.button("Run simulated failure (corrupted PDF + dense disabled)", key="sim_fail_btn"):
        tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_ui_fail_"))
        bad = tmp_dir / "deliberately_unreadable.pdf"
        bad.write_bytes(b"%PDF-1.4\ncorrupted test file for failure demonstration\n\x00\x01")
        try:
            ingestion.extract_pdf_page(bad, 1, language="en", mode="native_text_or_ocr")
            st.warning("Unexpected success on corrupted PDF.")
        except ingestion.IngestionError as exc:
            st.error(f"Step failed: `{exc.failed_step}` — {exc.message}\n\nDetail: {exc.detail}")
            st.json(exc.as_dict())
        except Exception as exc:
            st.error(f"Unexpected failure: {type(exc).__name__} — {exc}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            eng = SearchEngine(load_dense=False)
            res = eng.search("What does Section 74 say about penalty?", method="hybrid", top_k=3, use_cache=False)
            st.warning(f"Optional dense index unavailable → Hybrid degraded to Sparse. Failed step: `{(res.get('degraded') or {}).get('failed_step')}`. "
                       f"Usable baseline returned {len(res['results'])} results; first doc `{res['results'][0]['document_id'] if res['results'] else None}`.")
        except Exception as exc:
            st.error(f"Degraded search also failed: {exc}")

    perf = load_json(config.PERF_DIR / "performance_results.json", "Performance measurements", "python scripts/08_measure_performance.py")
    if perf:
        with st.expander("Latency and memory measurements (same machine, full corpus)"):
            st.write(perf["workload"])
            rows = []
            for m, d in perf["search_method_times_uncached"].items():
                rows.append({"method (uncached)": m, "mean ms": d["mean_ms"], "median ms": d["median_ms"], "runs": d["runs"]})
            opt = perf["optimisation"]
            rows.append({"method (hybrid)": "before: uncached", "mean ms": opt["before"]["latency"]["mean_ms"], "median ms": opt["before"]["latency"]["median_ms"], "runs": opt["before"]["runs"]})
            rows.append({"method (hybrid)": "after: cold miss", "mean ms": opt["after_cold_first_request"]["latency"]["mean_ms"], "median ms": opt["after_cold_first_request"]["latency"]["median_ms"], "runs": opt["after_cold_first_request"]["runs"]})
            rows.append({"method (hybrid)": "after: warm cache", "mean ms": opt["after_warm_repeat_request"]["latency"]["mean_ms"], "median ms": opt["after_warm_repeat_request"]["latency"]["median_ms"], "runs": opt["after_warm_repeat_request"]["runs"]})
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.write("**Changed step:**", opt["changed_step"])
            st.write("**Quality check:** top-5 chunk IDs identical before/after:", opt["quality_check"]["top5_chunk_ids_identical_before_after"], "/", opt["quality_check"]["total_queries"])
            st.json(opt["memory_mib"])
            st.success(opt["decision"])
            st.caption("Growth note: if the corpus grew 10x, dense query time stays flat (indexed matrix multiply), while passage embedding build time and RAM grow linearly; Sparse postings memory and BM25 scoring grow with vocabulary. A GPU would mainly speed index building and reranking/meeting inference, not the sparse lookup.")


def CLIENTS_LABEL(matter_id: str) -> str:
    return {"matter-a": "Client A (Aster Components / Horizon Assemblies)", "matter-b": "Client B (Malabar Trading / Coastal Devices)"}.get(matter_id, matter_id)

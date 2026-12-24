"""Client review, dynamic comparison, claims, meetings/minutes, isolation, and dependability."""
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
from .search import SearchEngine
from .ui_common import format_dict_bullets, format_inline_summary, humanize_label, load_json, section_header, short_hash


def CLIENTS_LABEL(matter_id: str) -> str:
    return {
        "matter-a": "Client A · Aster / Horizon",
        "matter-b": "Client B · Malabar / Coastal",
    }.get(matter_id, matter_id)


def _ev_detail(ev: dict | None, label: str) -> None:
    if not ev:
        st.caption(f"{label}: no evidence span recorded.")
        return
    st.markdown(f"**{label}** — `{ev.get('document_id')} {ev.get('version_id')}`, p.{ev.get('page')}, offsets {ev.get('offset_start')}–{ev.get('offset_end')}")
    st.caption(f"`{ev.get('source_file')}` ({ev.get('offset_representation')})")
    st.code(ev.get("exact_text", ""))


def render(access, client: str, engine) -> None:
    section_header(
        f"Client Review — {CLIENTS_LABEL(client)}",
        "Payment comparison, claim verification, meeting minutes, isolation checks, and performance.",
        badge="Tasks 4–5",
    )
    try:
        comp = compare_client_accounts(client, access)
    except AccessDenied as exc:
        st.error(exc.message)
        return
    docs = access.documents_for_matter(client)

    sub_pay, sub_claims, sub_meet, sub_ops = st.tabs([
        "Payments",
        "Claims",
        "Meetings",
        "Checks & perf",
    ])

    # ---- Sub-tab 1: Payments & invoice ----
    with sub_pay:
        active_ver = (
            access.active_version(client, "matter-a-response")
            if client == "matter-a"
            else access.active_version(client, "matter-b-response")
        )
        cols = st.columns(2)
        if client == "matter-a":
            columns = [("Petition", comp["petition"]), (f"Reply ({active_ver})", comp["response"])]
        else:
            note = next((d for d in docs if d["document_id"] == "matter-b-note"), None)
            from .comparison import extract_payment_fields
            columns = [
                ("Client B private note", extract_payment_fields(note) if note else None),
                ("Client B response", comp["response"]),
            ]

        for col, (title, fields) in zip(cols, columns):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    if not fields:
                        st.caption("No matching document exists in this matter folder.")
                    else:
                        st.caption(f"`{fields['document_id']}` · {fields['version_id']} · `{fields['source_file']}`")
                        st.markdown(
                            f"- **Status:** {humanize_label(fields['payment_status']['value'])}\n"
                            f"- **Amount:** {fields['amount_paid']['display']}\n"
                            f"- **Date:** {fields['payment_date']['display']}"
                        )
                        st.caption(fields["payment_date"]["note"])
                        with st.expander("View source evidence"):
                            _ev_detail(fields["payment_status"]["evidence"], "Payment status")
                            _ev_detail(fields["amount_paid"]["evidence"], "Amount")
                            _ev_detail(fields["payment_date"]["evidence"], "Payment date")

        if comp["comparison"]:
            def _fmt_vals(vals):
                if isinstance(vals, dict):
                    return ", ".join(f"{humanize_label(k)}: {humanize_label(v)}" for k, v in vals.items())
                if isinstance(vals, list):
                    return ", ".join(humanize_label(v) for v in vals)
                return humanize_label(vals)
            summary_txt = "; ".join(
                f"{humanize_label(c['field'])} → {humanize_label(c['result'])} ({_fmt_vals(c.get('values'))})"
                for c in comp["comparison"]
            )
            st.warning(f"Disagreement flagged: {summary_txt}")
        st.caption(comp["disclaimer"])

        if client == "matter-a":
            old = access.resolve_citation("matter-a", "matter-a-response", "v1")
            doc_v1 = old["document"]
            with st.expander(f"Old citation check (resolves to immutable v1; current is {old['current_active_version']})"):
                st.info(old["notice"])
                st.write(f"v1 offsets 307–360: “{doc_v1['text'][307:360]}”")
                st.caption(f"Version `{doc_v1['version_id']}` · SHA-256 `{short_hash(doc_v1['sha256'], 16)}`")

        st.markdown("**Invoice answer (active matter + public law)**")
        inv = client_invoice_answer(client, access)
        rows = [{
            "Document": r["document_id"],
            "Version": r["version_id"],
            "Current": r["is_current_version"],
            "Status": humanize_label(r["payment_status"]),
            "Amount": r["amount_paid"],
            "Date": r["payment_date"],
            "Unpaid": r["unpaid_remainder"],
            "No-dues cert": r["no_dues_certificate"],
        } for r in inv["rows"]]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        with st.expander("Invoice source evidence (JSON)"):
            for r in inv["rows"]:
                st.markdown(f"**{r['document_id']} `{r['version_id']}`**")
                st.json(r["evidence"])
        if client == "matter-b":
            joined = " ".join(str(x) for x in rows) + str(inv["scope"])
            if "A-CEDAR-741" not in joined and "Aster" not in joined:
                st.success("Isolation check passed: Client A private markers are absent.")
            else:
                st.error("WARNING: Client A marker found!")

    # ---- Sub-tab 2: Claim checks ----
    with sub_claims:
        claims = load_json(config.CLAIMS_DIR / "claim_predictions.json", "Claim predictions", "python scripts/07_evaluate_review.py")
        if claims:
            s = claims["summary"]
            dc = s["decision_counts"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{s['accuracy']:.3f}", f"{s['correct']}/{s['cases']} correct", delta_color="off")
            c2.metric("Supported", dc.get("supported", 0))
            c3.metric("Unsupported", dc.get("unsupported", 0))
            c4.metric("False accepts", s["unsupported_wrongly_accepted"], f"FAR {s['false_acceptance_rate']:.3f}", delta_color="off")
            needs_rev = dc.get("needs_review", 0)
            st.caption(
                f"Needs review: {needs_rev} · Supported accepted: {s['supported_claims_accepted']} · {s['scoring_rule']}"
            )

            if client == "matter-a":
                rows = [{
                    "ID": p.get("claim_id"),
                    "Claim": p.get("claim"),
                    "Cited": f"{p.get('cited_document_id')} {p.get('cited_version_id')}",
                    "Decision": humanize_label(p.get("decision")),
                    "Expected": humanize_label(p.get("expected")),
                    "OK": p.get("correct"),
                    "Reason": p.get("reason"),
                } for p in claims["predictions"]]
                st.dataframe(rows, use_container_width=True, hide_index=True)
                with st.expander("Counterfactual & wrong-matter detail (C03, C04, C07)"):
                    for cid in ("C03", "C04", "C07"):
                        p = next(x for x in claims["predictions"] if x["claim_id"] == cid)
                        st.markdown(f"**{cid}** — {p['claim']}")
                        st.caption(f"{p['cited_document_id']} `{p['cited_version_id']}` · **{humanize_label(p['decision'])}** · {p['reason']}")
                        if p.get("cited_text"):
                            st.code(p["cited_text"])
                        else:
                            st.caption("Private cited text not opened or returned (permission denied before access).")
            else:
                rows = [{
                    "ID": p.get("claim_id"),
                    "Decision": humanize_label(p.get("decision")),
                    "Expected": humanize_label(p.get("expected")),
                    "OK": p.get("correct"),
                    "Code": p.get("reason_code"),
                } for p in claims["predictions"]]
                st.dataframe(rows, use_container_width=True, hide_index=True)
                st.info("Claim text and cited evidence are hidden in Client B because these claims cite Client A documents.")

            st.caption(f"Limitation: {s['limitations']}")
            if st.button("Re-run claim checks", key="rerun_claims"):
                run_claim_checks(access)
                st.rerun()

    # ---- Sub-tab 3: Meetings & minutes ----
    with sub_meet:
        if client != "matter-a":
            denied = None
            try:
                access.get_private_meeting("matter-b", "matter-a-meeting")
            except AccessDenied as exc:
                denied = exc.message
            st.warning(
                "Client A's meeting transcript, predicted roles, minutes, and caches are private and blocked in Client B."
                + (f" ({denied})" if denied else "")
            )
        else:
            payload = load_json(
                config.MEETING_DIR / "client_a_predictions.json",
                "Client A meeting predictions/minutes",
                "python scripts/07_evaluate_review.py",
            )
            if payload is None:
                if st.button("Generate Client A predictions and minutes", key="gen_client_a"):
                    try:
                        model, tok = load_predictor()
                        row = client_a_row()
                        preds = __import__("vaidh.meeting_model", fromlist=["predict_meeting_row"]).predict_meeting_row(row, model, tok)
                        minutes = generate_minutes(row, preds)
                        payload = {
                            "meeting_id": row["meeting_id"], "matter_id": "matter-a", "source_file": row["source_file"],
                            "span_count": len(preds), "predictions": preds, "minutes": minutes,
                            "minutes_markdown": render_minutes_markdown(minutes),
                        }
                        access.cache_set(
                            "matter-a", "meeting", "matter-a-meeting", payload,
                            versions={"matter-a-meeting": row["source_sha256"], "meeting_model": saved_model_fingerprint()},
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Meeting model step failed: {type(exc).__name__} — {exc}. Run `python scripts/06_train_meeting_model.py` first.")

            if payload:
                st.caption(f"Meeting `{payload['meeting_id']}` · `{payload['source_file']}` · {payload['span_count']} spans · {payload['minutes']['disclaimer']}")
                sections = payload["minutes"]["sections"]
                all_items: list[tuple[str, dict]] = []
                section_defs = [
                    ("decisions", "Decisions"),
                    ("actions", "Actions"),
                    ("suggestions", "Tentative suggestions"),
                    ("statements", "Statements & legal points"),
                    ("open_questions", "Open questions"),
                    ("risks", "Risks"),
                    ("deadlines", "Deadlines"),
                    ("scheduled_events", "Scheduled events"),
                ]
                for key, title in section_defs:
                    items = sections.get(key, [])
                    if not items:
                        continue
                    with st.container(border=True):
                        st.markdown(f"**{title}** ({len(items)})")
                        for it in items:
                            all_items.append((title, it))
                            meta_bits = []
                            if key == "actions":
                                meta_bits.append(f"Assignee: {it['assignee']}")
                                meta_bits.append(f"Due: {it['deadline']}")
                                meta_bits.append(humanize_label(it["status"]))
                            elif key == "suggestions":
                                meta_bits.append(humanize_label(it["status"]))
                            tail = f"  \n*{' · '.join(meta_bits)}*" if meta_bits else ""
                            st.markdown(
                                f"- **{it.get('speaker')}** (`{it.get('span_id')}`): “{it.get('quote')}”{tail}"
                            )

                if all_items:
                    with st.expander("Inspect a minute item's source span"):
                        labels = [f"{it.get('span_id')} · {sec} · {it.get('speaker')}" for sec, it in all_items]
                        idx = st.selectbox(
                            "Select span",
                            range(len(all_items)),
                            format_func=lambda i: labels[i],
                            key="minute_span_inspect",
                        )
                        _, chosen = all_items[idx]
                        st.caption(
                            f"`{payload['source_file']}` · turn {chosen.get('turn_id')} · "
                            f"role: {humanize_label(chosen.get('predicted_role'))} (conf {chosen.get('confidence')}) · "
                            f"offsets {chosen.get('offset_start')}–{chosen.get('offset_end')}"
                        )
                        st.code(chosen.get("quote", ""))
                        if chosen.get("related_decision"):
                            st.json(chosen["related_decision"])

                with st.expander(f"Predicted roles table ({payload['span_count']} spans)"):
                    df = pd.DataFrame([{
                        "Span": p["span_id"], "Turn": p["turn_id"], "Speaker": p["speaker"],
                        "Role": humanize_label(p["role"]), "Conf": p["confidence"],
                        "Ref": humanize_label(p.get("reference_role_if_any")),
                        "Offsets": f"{p['offset_start']}–{p['offset_end']}", "Text": p["text"],
                    } for p in payload["predictions"]])
                    st.dataframe(df, use_container_width=True, hide_index=True)

                with st.expander("Minutes markdown"):
                    st.code(payload["minutes_markdown"])

        meeting_eval = load_json(config.MEETING_DIR / "evaluation.json", "Meeting model evaluation", "python scripts/06_train_meeting_model.py")
        if meeting_eval:
            with st.expander("Meeting model evaluation (10 public_eval meetings)"):
                rows = [
                    {
                        "Model": "Initial (untrained head)",
                        "Macro-F1": meeting_eval["initial_baseline"]["public_eval"]["macro_f1"],
                        "Micro / Acc": meeting_eval["initial_baseline"]["public_eval"]["micro_f1"],
                        "Dev macro-F1": meeting_eval["initial_baseline"]["dev"]["macro_f1"],
                    },
                    {
                        "Model": "Fine-tuned",
                        "Macro-F1": meeting_eval["fine_tuned"]["public_eval"]["macro_f1"],
                        "Micro / Acc": meeting_eval["fine_tuned"]["public_eval"]["micro_f1"],
                        "Dev macro-F1": meeting_eval["fine_tuned"]["dev"]["macro_f1"],
                    },
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)
                per = [{
                    "Role": b["role"], "Ref": b["reference_count"],
                    "Init P": a["precision"], "Init R": a["recall"], "Init F1": a["f1"],
                    "FT P": b["precision"], "FT R": b["recall"], "FT F1": b["f1"],
                } for a, b in zip(
                    meeting_eval["initial_baseline"]["public_eval"]["per_class"],
                    meeting_eval["fine_tuned"]["public_eval"]["per_class"],
                )]
                st.dataframe(per, use_container_width=True, hide_index=True)
                st.caption(" ".join(meeting_eval["limitations"]))

    # ---- Sub-tab 4: Checks & performance ----
    with sub_ops:
        scen = load_json(config.SCENARIO_DIR / "scenario_results.json", "Scenario check results", "python scripts/07_evaluate_review.py")
        if scen:
            c1, c2 = st.columns([1, 3.2])
            c1.metric("Checks passed", f"{scen['passed_count']}/{scen['total']}")
            with c2:
                st.dataframe(
                    [{"ID": c["id"], "Passed": c["passed"], "Action": c["action"]} for c in scen["checks"]],
                    use_container_width=True,
                    hide_index=True,
                )

            private_owner = {"revision": "matter-a", "scope-a": "matter-a", "scope-b": "matter-b"}
            with st.expander("Scenario details"):
                for c in scen["checks"]:
                    st.markdown(f"**`{c['id']}` — {'PASS' if c['passed'] else 'FAIL'}**")
                    owner = private_owner.get(c["id"])
                    if owner and owner != client:
                        st.caption(f"Details hidden: uses {owner} private data.")
                    else:
                        st.caption("Action: " + c["action"].replace("A-CEDAR-741", "A's private sentinel"))
                        st.caption("Expected: " + c["expected"].replace("A-CEDAR-741", "A's private sentinel"))
                        st.json(c["result"])

        b1, b2 = st.columns(2)
        if b1.button("Run scenario checks", use_container_width=True, key="run_scen_btn"):
            try:
                run_scenarios(access, run_claims=False)
                st.rerun()
            except Exception as exc:
                st.error(f"Scenario check failed: {type(exc).__name__} — {exc}")

        if b2.button("Simulate failure (bad PDF + no dense)", use_container_width=True, key="sim_fail_btn"):
            tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_ui_fail_"))
            bad = tmp_dir / "deliberately_unreadable.pdf"
            bad.write_bytes(b"%PDF-1.4\ncorrupted test file for failure demonstration\n\x00\x01")
            try:
                ingestion.extract_pdf_page(bad, 1, language="en", mode="native_text_or_ocr")
                st.warning("Unexpected success on corrupted PDF.")
            except ingestion.IngestionError as exc:
                st.error(f"Failed at `{exc.failed_step}` — {exc.message}")
                with st.expander("Error detail"):
                    st.json(exc.as_dict())
            except Exception as exc:
                st.error(f"Unexpected failure: {type(exc).__name__} — {exc}")
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            try:
                eng = SearchEngine(load_dense=False)
                res = eng.search("What does Section 74 say about penalty?", method="hybrid", top_k=3, use_cache=False)
                st.warning(
                    f"Dense unavailable → fell back to Sparse (`{(res.get('degraded') or {}).get('failed_step')}`). "
                    f"Returned {len(res['results'])} results."
                )
            except Exception as exc:
                st.error(f"Degraded search also failed: {exc}")

        perf = load_json(config.PERF_DIR / "performance_results.json", "Performance measurements", "python scripts/08_measure_performance.py")
        if perf:
            with st.expander("Latency & memory measurements"):
                hw = perf.get("hardware") or {}
                if hw:
                    st.caption(
                        f"Hardware: {hw.get('cpu', 'CPU')} · {hw.get('logical_cpus', '?')} logical CPUs · "
                        f"{hw.get('device', 'CPU only')} · Python {hw.get('python', '?')}"
                    )
                wl = perf.get("workload")
                st.markdown(format_dict_bullets(wl) if isinstance(wl, dict) else str(wl))
                rows = [
                    {"Mode": f"{m} (script loop)", "Mean ms": d["mean_ms"], "Median ms": d["median_ms"], "Runs": d["runs"]}
                    for m, d in perf["search_method_times_uncached"].items()
                ]
                opt = perf["optimisation"]
                rows += [
                    {"Mode": "hybrid (before: cold uncached)", "Mean ms": opt["before"]["latency"]["mean_ms"], "Median ms": opt["before"]["latency"]["median_ms"], "Runs": opt["before"]["runs"]},
                    {"Mode": "hybrid (after: cold miss)", "Mean ms": opt["after_cold_first_request"]["latency"]["mean_ms"], "Median ms": opt["after_cold_first_request"]["latency"]["median_ms"], "Runs": opt["after_cold_first_request"]["runs"]},
                    {"Mode": "hybrid (after: warm cache)", "Mean ms": opt["after_warm_repeat_request"]["latency"]["mean_ms"], "Median ms": opt["after_warm_repeat_request"]["latency"]["median_ms"], "Runs": opt["after_warm_repeat_request"]["runs"]},
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)
                st.caption(
                    "Note: in `script loop`, `hybrid` ran immediately after `dense` without clearing the in-memory "
                    "query-embedding cache (8.47 ms); `hybrid (before: cold uncached)` (152.07 ms) is the true uncached baseline."
                )
                st.caption(
                    f"Changed step: {opt['changed_step']} · Top-5 identical: "
                    f"{opt['quality_check']['top5_chunk_ids_identical_before_after']}/{opt['quality_check']['total_queries']}"
                )
                st.success(opt["decision"])
                st.markdown("**Memory (MiB)**")
                st.markdown(format_dict_bullets(opt["memory_mib"]))
                st.markdown("**Growth note (10× corpus)**")
                st.caption(
                    "If the corpus grew 10×, dense passage-embedding build time and RAM (embedding matrix + BM25 postings) "
                    "would scale linearly and hit CPU/memory limits first; per-query dense matrix multiply remains fast "
                    "until approximate nearest-neighbour indexing is needed. A GPU would mainly speed offline embedding "
                    "indexing, reranker feature encoding, and meeting-model inference—not sparse BM25 lookup."
                )

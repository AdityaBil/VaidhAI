"""Task 4/5 review pipeline: claims, scenarios, dynamic comparison check, Client A meeting minutes, demo answers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import config
from vaidh.answering import generate_answer
from vaidh.claims import run_claim_checks
from vaidh.comparison import client_invoice_answer, compare_client_accounts
from vaidh.evaluation import (evaluate_methods_on_queries, load_queries, load_references,
                              query_filters, query_question, score_passage_ranking)
from vaidh.graph import graph_retrieve, load_graph
from vaidh.matter_access import MatterAccess
from vaidh.meeting_model import load_predictor, predict_meeting_row, saved_model_fingerprint
from vaidh.minutes import client_a_row, generate_minutes, render_minutes_markdown
from vaidh.scenario_checks import run_all as run_scenarios
from vaidh.search import SearchEngine
from vaidh.utils import read_json, read_jsonl, write_json


def check_review_example(access: MatterAccess) -> dict:
    """Use data/references/review_example.json only to check dynamically extracted values."""
    ref = read_json(config.REVIEW_EXAMPLE_PATH)
    comp = compare_client_accounts(ref["matter_id"], access, response_version=ref.get("active_response_at_start", "v1"))
    results = []
    for f in ref["fields"]:
        name = f["field"]
        pet = comp["petition"][name]
        resp = comp["response"][name]
        pet_val = pet.get("value")
        resp_val = resp.get("value")
        ok_pet = pet_val == f["petition"]["value"]
        ok_resp = resp_val == f["response_v1"]["value"]
        ev_ok = {}
        for side, exp in (("petition", f["petition"]), ("response_v1", f["response_v1"])):
            ev = (comp["petition"] if side == "petition" else comp["response"])[name].get("evidence") or {}
            exp_ev = exp.get("evidence") or {}
            ev_ok[side] = (
                ev.get("document_id") == exp_ev.get("document_id")
                and ev.get("version_id") == exp_ev.get("version_id")
                and ev.get("offset_start") == exp_ev.get("offset_start")
                and ev.get("offset_end") == exp_ev.get("offset_end")
            )
        comparison_expected = f.get("comparison")
        comparison_actual = next((c["result"] for c in comp["comparison"] if c["field"] == name), None)
        results.append({
            "field": name,
            "petition_extracted": pet_val, "petition_expected": f["petition"]["value"], "petition_match": ok_pet,
            "response_v1_extracted": resp_val, "response_v1_expected": f["response_v1"]["value"], "response_v1_match": ok_resp,
            "evidence_offsets_match": ev_ok,
            "comparison_extracted": comparison_actual, "comparison_expected": comparison_expected,
            "comparison_match": (comparison_actual == comparison_expected) if comparison_expected else None,
        })
    out = {
        "check_use": "Reference file used only to check dynamically extracted values and evidence offsets.",
        "all_values_match": all(r["petition_match"] and r["response_v1_match"] for r in results),
        "all_evidence_offsets_match": all(all(r["evidence_offsets_match"].values()) for r in results),
        "fields": results,
    }
    write_json(config.CLAIMS_DIR / "review_example_check.json", out)
    return out


def build_client_a_meeting(access: MatterAccess) -> dict:
    """Run the saved fine-tuned meeting model on Client A's private transcript and cache under matter-a only."""
    config.ensure_dirs()
    row = client_a_row()
    transcript = (config.ROOT / row["source_file"]).read_text(encoding="utf-8")
    versions = {"matter-a-meeting": row["source_sha256"], "meeting_model": saved_model_fingerprint()}
    cached = access.cache_get("matter-a", "meeting", "matter-a-meeting", versions=versions)
    if cached:
        return cached
    model, tokenizer = load_predictor()
    preds = predict_meeting_row(row, model, tokenizer)
    minutes = generate_minutes(row, preds)
    markdown = render_minutes_markdown(minutes)
    payload = {
        "meeting_id": row["meeting_id"],
        "matter_id": "matter-a",
        "scope": "private_client_A_evidence",
        "source_file": row["source_file"],
        "transcript_sha256": row["source_sha256"],
        "span_count": len(preds),
        "predictions": preds,
        "minutes": minutes,
        "minutes_markdown": markdown,
    }
    write_json(config.MEETING_DIR / "client_a_predictions.json", payload)
    write_json(config.MEETING_DIR / "client_a_minutes.json", {"meeting_id": row["meeting_id"], "matter_id": "matter-a",
                                                              "minutes": minutes, "minutes_markdown": markdown})
    access.cache_set("matter-a", "meeting", "matter-a-meeting", payload, versions=versions)
    return payload


def demo_answers(engine: SearchEngine) -> dict:
    """Generate cited answers for the 10 public queries and Q10 graph off/on; save as demo evidence."""
    queries = load_queries()
    references = load_references()
    out = {"hybrid_off": {}, "q10_graph_on": None, "insufficient_example": None}
    for q in queries:
        qid = q["query_id"]
        question = query_question(q)
        flt = query_filters(q)
        res = engine.search(question, method="hybrid", court=flt["court"], date_to=flt["date_to"],
                            doc_type=flt["doc_type"], top_k=10, use_cache=False)
        ans = generate_answer(question, res["results"], graph_enabled=False)
        out["hybrid_off"][qid] = {
            "question": question, "filters": flt,
            "answer": ans,
            "top_chunk_ids": [r["chunk_id"] for r in res["results"][:5]],
        }
    q10 = next(q for q in queries if q["query_id"] == "Q10")
    question = query_question(q10)
    flt = query_filters(q10)
    base = engine.search(question, method="hybrid", court=flt["court"], date_to=flt["date_to"],
                         doc_type=flt["doc_type"], top_k=10, use_cache=False)["results"]
    g = graph_retrieve(engine, question, base, court=flt["court"], date_to=flt["date_to"], doc_type=flt["doc_type"], top_k=10)
    ans_on = generate_answer(question, g["results"], graph_enabled=True)
    out["q10_graph_on"] = {
        "question": question, "filters": flt, "answer": ans_on,
        "graph_passages_added": g["graph_passages_added"], "examined_paths": g["examined_paths"][:3],
        "blocked_links": g["blocked_links"][:10],
    }
    # Insufficient evidence example (typed unrelated question)
    unrelated = "What is the best recipe for a chocolate cake?"
    res_un = engine.search(unrelated, method="hybrid", top_k=10, use_cache=False)
    out["insufficient_example"] = {"question": unrelated, "answer": generate_answer(unrelated, res_un["results"])}
    write_json(config.SEARCH_EVAL_DIR / "demo_answers.json", out)
    return out


def main() -> None:
    access = MatterAccess()
    # 1) Claims
    claims = run_claim_checks(access)
    # 2) Dynamic comparison check against reference example (checking only)
    rev = check_review_example(access)
    # 3) Scenarios
    scen = run_scenarios(access, run_claims=False)
    # 4) Client A meeting + minutes
    client_a = build_client_a_meeting(access)
    # 5) Search/answers demo
    engine = SearchEngine()
    answers = demo_answers(engine)
    # 6) Re-run graph evaluation + search metrics with final graph
    from vaidh.graph import evaluate_graph
    graph_eval = evaluate_graph(engine)
    summary = {
        "claims_accuracy": claims["summary"]["accuracy"],
        "claims_counts": claims["summary"]["decision_counts"],
        "review_example_values_match": rev["all_values_match"],
        "review_example_offsets_match": rev["all_evidence_offsets_match"],
        "scenarios_passed": f"{scen['passed_count']}/{scen['total']}",
        "client_a_span_count": client_a["span_count"],
        "client_a_meeting_role_counts": client_a["minutes"]["counts_by_predicted_role"],
        "q10_graph": {"added": answers["q10_graph_on"]["graph_passages_added"],
                      "answer_status": answers["q10_graph_on"]["answer"]["status"]},
        "insufficient_example_status": answers["insufficient_example"]["answer"]["status"],
        "graph_eval_summary": graph_eval["summary"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

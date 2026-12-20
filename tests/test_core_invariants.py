"""Focused unit and invariant tests for the Vaidh baseline.

All tests leave data/ and artifacts/ completely untouched (writes go to tmp_path).
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from vaidh import claims, config, meeting_model, reranker
from vaidh.matter_access import AccessDenied, MatterAccess
from vaidh.utils import read_json, read_jsonl, sha256_file


@pytest.fixture()
def isolated_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MatterAccess:
    """MatterAccess backed by real read-only documents.json but temp state and cache dirs."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    docs_path = config.INGEST_DIR / "documents.json"
    ingestion = read_json(docs_path)
    access = MatterAccess(ingestion=ingestion)
    access.state_path = tmp_path / "client_state.json"
    access.state = {
        "matters": {
            "matter-a": {"active_versions": {"matter-a-petition": "v1", "matter-a-response": "v1"}},
            "matter-b": {"active_versions": {"matter-b-note": "v1", "matter-b-response": "v1"}},
        },
        "aliases": {},
    }
    access.save()
    return access


# ---------------------------------------------------------------------------
# 1. Matter isolation
# ---------------------------------------------------------------------------

def test_cross_matter_document_access_denied(isolated_access: MatterAccess) -> None:
    with pytest.raises(AccessDenied):
        isolated_access.get_client_document("matter-b", "matter-a-response", "v1")
    with pytest.raises(AccessDenied):
        isolated_access.get_client_document("matter-b", "matter-a-petition", "v1")
    with pytest.raises(AccessDenied):
        isolated_access.get_client_document("matter-a", "matter-b-note", "v1")
    with pytest.raises(AccessDenied):
        isolated_access.documents_for_matter("matter-unknown")

    b_docs = isolated_access.documents_for_matter("matter-b")
    assert b_docs
    assert all(d["matter_id"] == "matter-b" for d in b_docs)
    assert all("A-CEDAR-741" not in (d.get("text") or "") for d in b_docs)


def test_cross_matter_private_meeting_denied(isolated_access: MatterAccess) -> None:
    a_meetings = isolated_access.private_meetings_for_matter("matter-a")
    assert any(m["document_id"] == "matter-a-meeting" for m in a_meetings)

    b_meetings = isolated_access.private_meetings_for_matter("matter-b")
    assert all(m["document_id"] != "matter-a-meeting" for m in b_meetings)

    # Even though matter-a-meeting sits in public_eval, Client B must be denied.
    with pytest.raises(AccessDenied):
        isolated_access.get_private_meeting("matter-b", "matter-a-meeting")


def test_wrong_matter_claim_never_leaks_text(isolated_access: MatterAccess) -> None:
    res = claims.check_claim(
        claim="Client A's reply says the invoice was paid.",
        evidence={"document_id": "matter-a-response", "version_id": "v1", "offset_start": 0, "offset_end": 50},
        claim_matter="matter-b",
        access=isolated_access,
    )
    assert res["decision"] == "unsupported"
    assert res["reason_code"] == "wrong_matter_evidence"
    assert res["permitted"] is False
    assert "cited_text" not in res
    assert "A-CEDAR-741" not in json.dumps(res)


# ---------------------------------------------------------------------------
# 2. Duplicate and version handling
# ---------------------------------------------------------------------------

def test_identical_pdf_imported_as_alias_only(isolated_access: MatterAccess) -> None:
    orig = config.DATA / "raw_pdfs" / "statute_contract_source_hi.pdf"
    dup = config.DATA / "raw_pdfs" / "statute_contract_source_hi_duplicate.pdf"
    assert sha256_file(orig) == sha256_file(dup)

    before_count = len(isolated_access.ingestion["registry"])
    out = isolated_access.import_upload(dup, matter_id="matter-a")
    assert out["status"] == "duplicate_alias"
    assert out["decision"] == "identical_content_same_sha256_keep_alias_only"
    assert out["sha256"] == sha256_file(orig)
    assert len(isolated_access.ingestion["registry"]) == before_count
    # Re-importing the same duplicate filename must not append duplicate alias entries.
    isolated_access.import_upload(dup, matter_id="matter-a")
    assert isolated_access.state["aliases"][out["document_id"]].count(dup.name) == 1


def test_version_switch_keeps_old_citation_immutable(isolated_access: MatterAccess) -> None:
    v1 = isolated_access.get_client_document("matter-a", "matter-a-response", "v1")
    v2 = isolated_access.get_client_document("matter-a", "matter-a-response", "v2")
    assert v1["sha256"] != v2["sha256"]
    assert "28 March 2026" in v1["text"]
    assert "30 March 2026" in v2["text"]

    assert isolated_access.active_version("matter-a", "matter-a-response") == "v1"
    isolated_access.set_active_version("matter-a", "matter-a-response", "v2")
    assert isolated_access.active_version("matter-a", "matter-a-response") == "v2"

    resolved = isolated_access.resolve_citation("matter-a", "matter-a-response", "v1")
    assert resolved["document"]["sha256"] == v1["sha256"]
    assert resolved["requested_version"] == "v1"
    assert resolved["current_active_version"] == "v2"
    assert resolved["newer_version_available"] is True
    assert "28 March 2026" in resolved["document"]["text"]


# ---------------------------------------------------------------------------
# 3. Claim checker: reference_status must never be checker input
# ---------------------------------------------------------------------------

def test_claim_checker_never_accepts_or_reads_reference_status() -> None:
    sig = inspect.signature(claims.check_claim)
    assert "reference_status" not in sig.parameters
    assert list(sig.parameters.keys()) == ["claim", "evidence", "claim_matter", "access"]

    src = Path(claims.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for fn_name in ("_resolve_evidence", "check_claim"):
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        fn_src = ast.unparse(fn_node)
        assert "reference_status" not in fn_src


def test_claim_decisions_invariant_to_flipped_reference_status(
    isolated_access: MatterAccess, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_rows = read_jsonl(config.CLAIM_CHECKS_PATH)
    flipped_rows = [
        {
            **r,
            "reference_status": (
                "unsupported_attribution"
                if r["reference_status"] == "supported_as_party_assertion"
                else "supported_as_party_assertion"
            ),
        }
        for r in orig_rows
    ]
    written: list[dict] = []
    monkeypatch.setattr(claims, "write_json", lambda _path, payload: written.append(payload))

    monkeypatch.setattr(claims, "read_jsonl", lambda _path: orig_rows)
    out_orig = claims.run_claim_checks(isolated_access)

    monkeypatch.setattr(claims, "read_jsonl", lambda _path: flipped_rows)
    out_flip = claims.run_claim_checks(isolated_access)

    for a, b in zip(out_orig["predictions"], out_flip["predictions"]):
        assert a["claim_id"] == b["claim_id"]
        assert a["decision"] == b["decision"]
        assert a["reason_code"] == b["reason_code"]
        assert a["expected"] != b["expected"]

    # Counterfactual check: C03 (v1, 28 March) supported; C04 (v2, 30 March) unsupported.
    by_id = {p["claim_id"]: p for p in out_orig["predictions"]}
    assert by_id["C03"]["decision"] == "supported"
    assert by_id["C04"]["decision"] == "unsupported"
    assert by_id["C04"]["reason_code"] == "date_mismatch"


# ---------------------------------------------------------------------------
# 4. Cache version keys and cross-matter cache isolation
# ---------------------------------------------------------------------------

def test_cache_keys_enforce_matter_and_version(isolated_access: MatterAccess) -> None:
    key = "search|hybrid|q=section-74"
    isolated_access.cache_set("matter-a", "search", key, {"ans": "v1-payload"}, versions={"matter-a-response": "v1"})

    assert isolated_access.cache_get("matter-a", "search", key, versions={"matter-a-response": "v1"}) == {"ans": "v1-payload"}
    assert isolated_access.cache_get("matter-a", "search", key, versions={"matter-a-response": "v2"}) is None
    assert isolated_access.cache_get("matter-b", "search", key, versions={"matter-a-response": "v1"}) is None

    # Even if a matter-a payload is planted directly inside matter-b's cache path, reject it.
    b_path = isolated_access._cache_path("matter-b", "search", key)
    b_path.parent.mkdir(parents=True, exist_ok=True)
    b_path.write_text(
        json.dumps({"matter_id": "matter-a", "namespace": "search", "key": key,
                    "versions": {"matter-a-response": "v1"}, "value": "A-CEDAR-741"}),
        encoding="utf-8",
    )
    assert isolated_access.cache_get("matter-b", "search", key, versions={"matter-a-response": "v1"}) is None


# ---------------------------------------------------------------------------
# 5. Reranker pooling and split hygiene
# ---------------------------------------------------------------------------

def test_reranker_public_eval_uses_shared_pools_and_no_leakage() -> None:
    pub = read_json(config.RERANKER_DIR / "public_eval_results.json")
    assert len(pub["per_query"]) == 10
    for pq in pub["per_query"]:
        assert pq["same_pool_for_all_methods"] is True
        assert pq["pool_size"] <= config.HYBRID_POOL_SIZE
        pool_set = set(pq["pool_chunk_ids"])
        assert len(pool_set) == pq["pool_size"]
        for method_name in ("hybrid_baseline", "full_with_hard_negatives", "no_hard_negatives"):
            order = pq["methods"][method_name]["all_pool_order"]
            assert set(order) == pool_set
            assert len(order) == pq["pool_size"]

    # Checked pairs: train/validation families disjoint and public reference docs excluded.
    pairs = read_jsonl(config.CHECKED_PAIRS_PATH)
    train_fams = {r["case_family_id"] for r in pairs if r["question_split"] == "train"}
    val_fams = {r["case_family_id"] for r in pairs if r["question_split"] == "validation"}
    assert train_fams.isdisjoint(val_fams)

    refs = read_jsonl(config.REFERENCES_PATH)
    ref_doc_ids = {ref["document_id"] for row in refs for ref in row.get("relevant_passages", [])}
    assert ref_doc_ids, "expected non-empty reference document set"
    pair_doc_ids = {r["document_id"] for r in pairs}
    assert pair_doc_ids.isdisjoint(ref_doc_ids)


def test_evaluate_rerankers_public_shares_exact_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Copy real frozen manifest and models into tmp_path so artifacts/ stays untouched.
    fake_dir = tmp_path / "reranker"
    fake_dir.mkdir()
    for fn in ("freeze_manifest.json", "model_full_with_hard_negatives.joblib", "model_no_hard_negatives.joblib"):
        (fake_dir / fn).write_bytes((config.RERANKER_DIR / fn).read_bytes())
    monkeypatch.setattr(config, "RERANKER_DIR", fake_dir)

    class FakeEngine:
        def __init__(self) -> None:
            self.calls = 0

        def search(self, query, method="hybrid", court=None, date_to=None, doc_type=None, top_k=20, use_cache=False):
            self.calls += 1
            return {
                "results": [
                    {
                        "chunk_id": f"doc-{i}#c000",
                        "document_id": f"doc-{i}",
                        "text_sha256": "deadbeef",
                        "title": f"Doc {i}",
                        "offset_start": 0,
                        "offset_end": 120,
                        "page": 1,
                        "score": 1.0 / (i + 1),
                        "text": f"Passage text number {i} for query terms.",
                    }
                    for i in range(6)
                ]
            }

    class FakeExtractor:
        def features(self, question: str, passages: list[str], mode: str = "zclean7") -> np.ndarray:
            ncols = 7 if mode == "zclean7" else 4
            return np.array(
                [[float(i), 0.1 * i, 0.5, 0.4, 0.2, 0.0, 2.0][:ncols] for i in range(len(passages))],
                dtype=np.float64,
            )

    eng = FakeEngine()
    out = reranker.evaluate_rerankers_public(eng, extractor=FakeExtractor())
    assert eng.calls == 10  # exactly one Hybrid pool fetched per query
    assert all(pq["pool_size"] == 6 and pq["same_pool_for_all_methods"] for pq in out["per_query"])


# ---------------------------------------------------------------------------
# 6. Meeting label mapping and context rule
# ---------------------------------------------------------------------------

def test_meeting_label_mapping_matches_saved_evaluation() -> None:
    label_ids, label_names = meeting_model.load_label_schema()
    assert label_ids == list(range(12))
    assert len(label_names) == 12
    ev = read_json(config.MEETING_DIR / "evaluation.json")
    assert ev["label_order"] == label_names


def test_meeting_context_rule_boundaries_and_window() -> None:
    prev_words = [f"p{i}" for i in range(30)]
    next_words = [f"n{i}" for i in range(30)]
    spans = [
        {"text": " ".join(prev_words)},
        {"text": "target sentence here"},
        {"text": " ".join(next_words)},
    ]

    first = meeting_model.build_context_text(spans, 0)
    assert first.startswith("[CTX] ")
    assert first == f"[CTX] {spans[0]['text']} [CTX] {spans[1]['text']}"

    mid = meeting_model.build_context_text(spans, 1)
    left, target, right = mid.split(" [CTX] ")
    assert left.split() == prev_words[-meeting_model.NEIGHBOUR_WORDS :]
    assert target == "target sentence here"
    assert right.split() == next_words[: meeting_model.NEIGHBOUR_WORDS]

    last = meeting_model.build_context_text(spans, 2)
    assert last.endswith("[CTX]")
    assert "target sentence here" in last


def test_meeting_examples_input_excludes_labels() -> None:
    _, label_names = meeting_model.load_label_schema()
    l2i = {name: i for i, name in enumerate(label_names)}
    examples = meeting_model.make_examples("public_eval", l2i)
    assert len(examples) == 337
    # Input passed to the encoder must be pure transcript context (no JSON label tags or split names).
    for ex in examples:
        mi = ex["model_input"]
        assert "[CTX]" in mi
        assert "public_eval" not in mi
        assert "label_id" not in mi
        assert "reference_status" not in mi


# ---------------------------------------------------------------------------
# 7. Regression tests for deep optimization upgrades
# ---------------------------------------------------------------------------

def test_normalize_ocr_text_converts_devanagari_digits_without_mutating_raw() -> None:
    from vaidh import ingestion

    raw = "राशि ४,८०,००० रुपये, वर्षः २O२6, नियमI"
    norm = ingestion.normalize_ocr_text(raw, language="hi")
    assert "४,८०,०००" in raw  # caller's raw string is immutable
    assert "4,80,000" in norm
    assert "2026" in norm
    assert "वर्ष:" in norm
    assert "नियम।" in norm


def test_meeting_v2_meta_wide_excludes_speaker_names_and_labels() -> None:
    _, label_names = meeting_model.load_label_schema()
    l2i = {name: i for i, name in enumerate(label_names)}
    examples = meeting_model.make_examples("public_eval", l2i, input_mode="v2_meta_wide")
    assert len(examples) == 337
    speaker_names = {ex["speaker"] for ex in examples if ex.get("speaker")}
    for ex in examples:
        mi = ex["model_input"]
        header = mi.split(" | P2:")[0]
        assert "[TGT]" in mi and "[/TGT]" in mi
        assert "public_eval" not in mi
        assert "reference_status" not in mi
        for sp in speaker_names:
            assert sp not in header
        for lab in label_names:
            assert lab not in header


def test_search_index_fingerprint_tracks_model_and_weights() -> None:
    from vaidh.search import SearchEngine

    eng = SearchEngine(load_dense=False)
    fp = eng.index_fingerprint
    assert config.EMBED_MODEL_NAME in fp
    assert f"k1={config.SPARSE_K1}" in fp
    assert f"rrf={config.RRF_K}" in fp
    assert f"ws={config.HYBRID_SPARSE_WEIGHT}" in fp


def test_claims_handles_passive_negation_and_ligature(isolated_access: MatterAccess) -> None:
    # NFKC ligature normalization inside _norm should match "certiﬁcate" against "certificate"
    assert "certificate" in claims._norm("no-dues certiﬁcate")
    # Negated settlement denial must not be accepted as supported
    ev = {"document_id": "matter-a-response", "version_id": "v1", "offset_start": 0, "offset_end": 400}
    res = claims.check_claim(
        claim="Client A's reply confirms that the invoice was settled in full and no sum remains due.",
        evidence=ev,
        claim_matter="matter-a",
        access=isolated_access,
    )
    assert res["decision"] != "supported"


def test_reranker_reuses_precomputed_passage_embeddings() -> None:
    class StubBM25:
        doc_len = np.array([10.0, 12.0])
        k1 = 1.2
        b = 0.75
        idf = {"section": 1.0, "penalty": 1.5}

    class FailOnPassageEncode:
        def encode(self, texts: list[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
            assert is_query, "passage embedding should come from engine.embeddings, not embedder.encode"
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    class StubEngine:
        bm25 = StubBM25()
        dense_available = True
        embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        embedder = FailOnPassageEncode()

        def embed_query(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    ext = reranker.FeatureExtractor(StubEngine())
    X = ext.features("section penalty", ["Section 74 penalty", "Unrelated text"], chunk_indices=[0, 1])
    assert X.shape == (2, len(reranker.FEATURES))
    assert X[0, 1] > X[1, 1]  # cosine_z favours chunk 0 aligned with query vector

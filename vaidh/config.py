"""Central paths and model choices. All paths are relative to the project root."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
ANNOTATIONS = ROOT / "annotations"

# Supplied data (read-only)
CORPUS_DOCS = DATA / "clean_corpus" / "documents.jsonl"
CORPUS_SPLITS = DATA / "clean_corpus" / "splits.jsonl"
REQUIRED_INPUTS = DATA / "required_inputs.json"
DOCUMENT_MANIFEST = DATA / "document_manifest.json"
QUERIES_PATH = DATA / "evaluation" / "retrieval_queries.jsonl"
REFERENCES_PATH = DATA / "evaluation" / "retrieval_reference_passages.jsonl"
OCR_REFERENCE_PATH = DATA / "references" / "ocr_ground_truth.jsonl"
REVIEW_EXAMPLE_PATH = DATA / "references" / "review_example.json"
CLAIM_CHECKS_PATH = DATA / "references" / "claim_checks.jsonl"
SCENARIO_CHECKS_PATH = DATA / "scenario_checks.json"
MEETINGS_DIR = DATA / "meetings"

# Artifact locations
INGEST_DIR = ARTIFACTS / "ingestion"
CORPUS_DIR = ARTIFACTS / "corpus"
INDEX_DIR = ARTIFACTS / "index"
SEARCH_EVAL_DIR = ARTIFACTS / "search_eval"
GRAPH_DIR = ARTIFACTS / "graph"
RERANKER_DIR = ARTIFACTS / "reranker"
MEETING_DIR = ARTIFACTS / "meeting"
CLAIMS_DIR = ARTIFACTS / "claims"
CACHE_DIR = ARTIFACTS / "cache"
LOGS_DIR = ARTIFACTS / "logs"
PERF_DIR = ARTIFACTS / "performance"
SCENARIO_DIR = ARTIFACTS / "scenario_checks"
CHECKED_PAIRS_PATH = ANNOTATIONS / "checked_pairs.jsonl"

ALL_DIRS = [
    ARTIFACTS, INGEST_DIR, CORPUS_DIR, INDEX_DIR, SEARCH_EVAL_DIR, GRAPH_DIR,
    RERANKER_DIR, MEETING_DIR, CLAIMS_DIR, CACHE_DIR, LOGS_DIR, PERF_DIR,
    SCENARIO_DIR, ANNOTATIONS,
]

# Local models (runtime app strictly CPU-only, no API keys)
EMBED_MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBED_POOLING = "cls"  # "mean" or "cls" (BGE uses "cls")
EMBED_MAX_LENGTH = 512  # clamped to model.config.max_position_embeddings (was 192, which truncated 84.6% of chunks!)
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_PASSAGE_PREFIX = ""

MEETING_BASE_MODEL = "BAAI/bge-base-en-v1.5"  # won dev ablation (0.8385 vs 0.8290 bert-small)
MEETING_INPUT_MODE = "v2_meta_wide"
MEETING_MAX_LEN = 256
OCR_LANGS = {"en": ["en"], "hi": ["hi", "en"]}

# Local fallbacks / rules
EMBED_DIM_FALLBACK = 512

# Search defaults (tuned on 48 non-public validation queries; zero Q01-Q10 touch)
SPARSE_K1 = 1.2
SPARSE_B = 0.75
RRF_K = 40
HYBRID_SPARSE_WEIGHT = 0.5
CANDIDATES_PER_RETRIEVER = 60
HYBRID_POOL_SIZE = 20
METRIC_CUTOFF = 5

# Chunking defaults (do not reclean corpus text)
CHUNK_TARGET_CHARS = 1000
CHUNK_OVERLAP_CHARS = 160
CHUNK_MIN_CHARS = 220

# Graph: fixed set of 12 public records (10-15 allowed, includes judgments + statutes)
GRAPH_DOC_IDS = [
    "statute-contract-extract",
    "statute-arbitration-extract",
    "statute-limitation-extract",
    "sc-796c056cd27c4167",  # Fateh Chand v Balkishan Das (Q01)
    "sc-7e4e483983b04ca5",  # Maula Bux v Union of India (Q02)
    "sc-2438a5933b0f5db1",  # ONGC v Saw Pipes (Q03)
    "sc-efbf193a24e75f12",  # R.L. Kalathia v State of Gujarat (Q04/Q10)
    "sc-4c4284c9c3e39208",  # Inder Singh Rekhi v DDA (Q05)
    "sc-abaf0e20b5b849c1",  # BSNL v Nortel Networks (Q06)
    "sc-8fcec41b4f558d04",  # Satyabrata Ghose v Mugneeram Bangur (Q07)
    "sc-cda23a965265eca6",  # K.K. Modi v K.N. Modi (Q08)
    "sc-ab2a746e4d3deaf9",  # National Insurance v Boghara Polyfab (Q10)
]
GRAPH_CASE_QUERY_IDS = ["Q09", "Q04", "Q10"]
# Fixed petition-derived search question (identical across all methods)
PETITION_QUESTION = (
    "From the uploaded petition, find relevant law about a disputed full-and-final "
    "settlement, including material supporting and limiting further claims."
)

# Claim checker / answering thresholds (calibrated on 48 non-public legal queries vs 3 unrelated queries for bge-base-en-v1.5)
CANNOT_ANSWER_COSINE = 0.50


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def rel(path: Path | str) -> str:
    """Return a project-relative POSIX path for display and citations."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()

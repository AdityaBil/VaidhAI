"""Task 5: matter isolation, immutable document versions, and client-scoped cache."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from . import config
from .utils import get_logger, read_json, sha256_file, write_json

logger = get_logger("vaidh.matter_access", config.LOGS_DIR / "matter_access.log")

CLIENTS = {
    "matter-a": {"label": "Client A — Aster Components / Horizon Assemblies", "folder": "data/matters/matter-a"},
    "matter-b": {"label": "Client B — Malabar Trading / Coastal Devices", "folder": "data/matters/matter-b"},
}
PUBLIC_OWNER = "public"


class AccessDenied(RuntimeError):
    """Raised when a client requests evidence that belongs to another matter or is shared incorrectly."""

    def __init__(self, message: str, failed_step: str = "matter_access_check"):
        super().__init__(message)
        self.failed_step = failed_step
        self.message = message

    def as_dict(self) -> dict[str, str]:
        return {"status": "denied", "failed_step": self.failed_step, "message": self.message}


class MatterAccess:
    """Ownership checks run before retrieval and before returning cached results."""

    def __init__(self, ingestion: dict[str, Any] | None = None):
        config.ensure_dirs()
        if ingestion is None:
            path = config.INGEST_DIR / "documents.json"
            ingestion = read_json(path) if path.exists() else {"registry": [], "client_documents": [], "public_pages": []}
        self.ingestion = ingestion
        self.state_path = config.INGEST_DIR / "client_state.json"
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return read_json(self.state_path)
        state = {
            "matters": {
                "matter-a": {"active_versions": {"matter-a-petition": "v1", "matter-a-response": "v1"}},
                "matter-b": {"active_versions": {"matter-b-note": "v1", "matter-b-response": "v1"}},
            },
            "aliases": {},
        }
        write_json(self.state_path, state)
        return state

    def save(self) -> None:
        write_json(self.state_path, self.state)

    # ---- documents -------------------------------------------------------
    def client_documents(self) -> list[dict[str, Any]]:
        return [d for d in self.ingestion.get("client_documents", []) if d.get("status") == "ok"]

    def documents_for_matter(self, matter_id: str) -> list[dict[str, Any]]:
        if matter_id not in CLIENTS:
            raise AccessDenied(f"Unknown matter: {matter_id}")
        return [d for d in self.client_documents() if d["matter_id"] == matter_id]

    def get_client_document(self, matter_id: str, document_id: str, version_id: str | None = None) -> dict[str, Any]:
        """Return one client document only when it belongs to the requesting matter."""
        for d in self.client_documents():
            if d["document_id"] == document_id:
                if d["matter_id"] != matter_id:
                    raise AccessDenied(
                        f"Document {document_id} belongs to {d['matter_id']}, not {matter_id}."
                    )
                if version_id is None or d["version_id"] == version_id:
                    return d
        raise AccessDenied(f"Document {document_id} v{version_id} is not in matter {matter_id}.")

    def all_versions(self, matter_id: str, document_id: str) -> list[dict[str, Any]]:
        if matter_id not in CLIENTS:
            raise AccessDenied(f"Unknown matter: {matter_id}")
        return sorted(
            [d for d in self.client_documents() if d["matter_id"] == matter_id and d["document_id"] == document_id],
            key=lambda d: d["version_id"],
        )

    def active_version(self, matter_id: str, document_id: str) -> str:
        return self.state["matters"][matter_id]["active_versions"].get(document_id, "v1")

    def active_document(self, matter_id: str, document_id: str) -> dict[str, Any]:
        ver = self.active_version(matter_id, document_id)
        return self.get_client_document(matter_id, document_id, ver)

    def set_active_version(self, matter_id: str, document_id: str, version_id: str) -> dict[str, Any]:
        doc = self.get_client_document(matter_id, document_id, version_id)
        self.state["matters"][matter_id]["active_versions"][document_id] = version_id
        self.save()
        logger.info("Matter %s: %s active version set to %s", matter_id, document_id, version_id)
        return doc

    def resolve_citation(self, matter_id: str, document_id: str, version_id: str) -> dict[str, Any]:
        """Old citations stay tied to their version and flag newer copies."""
        doc = self.get_client_document(matter_id, document_id, version_id)
        versions = self.all_versions(matter_id, document_id)
        current = self.active_version(matter_id, document_id)
        latest = versions[-1]["version_id"] if versions else version_id
        newer_exists = any(v["version_id"] != version_id for v in versions)
        return {
            "document": doc,
            "requested_version": version_id,
            "current_active_version": current,
            "latest_available_version": latest,
            "newer_version_available": newer_exists,
            "notice": (
                f"You opened {document_id} {version_id}. A newer copy ({latest}) exists and is "
                f"{'currently selected' if current == latest else 'available'} in this matter folder. "
                f"This link still shows the original {version_id} text."
                if newer_exists
                else f"You opened the only supplied version ({version_id}) of {document_id}."
            ),
        }

    # ---- meetings --------------------------------------------------------
    def meeting_manifest(self) -> list[dict[str, Any]]:
        path = config.MEETINGS_DIR / "meeting_manifest.jsonl"
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def private_meetings_for_matter(self, matter_id: str) -> list[dict[str, Any]]:
        if matter_id not in CLIENTS:
            raise AccessDenied(f"Unknown matter: {matter_id}")
        return [m for m in self.meeting_manifest() if m.get("matter_id") == matter_id]

    def public_example_meetings(self) -> list[dict[str, Any]]:
        """Assessment example meetings that belong to neither client."""
        return [m for m in self.meeting_manifest() if not m.get("matter_id")]

    def get_private_meeting(self, matter_id: str, meeting_id: str) -> dict[str, Any]:
        for m in self.meeting_manifest():
            if m["document_id"] == meeting_id:
                if m.get("matter_id") != matter_id:
                    raise AccessDenied(
                        f"Meeting {meeting_id} is not private evidence of {matter_id}. "
                        "The public_eval split does not grant access to another client."
                    )
                return m
        raise AccessDenied(f"Meeting {meeting_id} is not in matter {matter_id}.")

    # ---- client-scoped cache --------------------------------------------
    def _cache_path(self, matter_id: str, namespace: str, key: str) -> Path:
        if matter_id not in CLIENTS:
            raise AccessDenied(f"Cache access requires a known matter, got {matter_id}")
        safe_key = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return config.CACHE_DIR / matter_id / namespace / f"{safe_key}.json"

    def cache_get(self, matter_id: str, namespace: str, key: str, versions: dict[str, str] | None = None) -> Any | None:
        """Read a cached result only if it belongs to this matter and the same document versions."""
        path = self._cache_path(matter_id, namespace, key)
        if not path.exists():
            return None
        try:
            payload = read_json(path)
        except Exception:
            return None
        if payload.get("matter_id") != matter_id:
            logger.warning("Rejected cache entry with mismatched matter_id at %s", path)
            return None
        if versions is not None and payload.get("versions") != versions:
            return None
        return payload.get("value")

    def cache_set(self, matter_id: str, namespace: str, key: str, value: Any,
                  versions: dict[str, str] | None = None) -> None:
        path = self._cache_path(matter_id, namespace, key)
        write_json(path, {"matter_id": matter_id, "namespace": namespace, "key": key,
                          "versions": versions or {}, "value": value})

    def clear_cache(self, matter_id: str | None = None) -> None:
        base = config.CACHE_DIR / matter_id if matter_id else config.CACHE_DIR
        if base.exists():
            shutil.rmtree(base)

    # ---- upload / duplicate / revision handling -------------------------
    def import_upload(self, source_path: Path | str, matter_id: str, document_id: str | None = None,
                      title: str | None = None) -> dict[str, Any]:
        """Import a file into a client folder: identical bytes become aliases, changed bytes become a new version."""
        if matter_id not in CLIENTS:
            raise AccessDenied(f"Unknown matter: {matter_id}")
        src = Path(source_path)
        if not src.exists():
            return {"status": "error", "failed_step": "upload_read", "message": f"File not found: {src}"}
        sha = sha256_file(src)
        # identical content anywhere in supplied registry -> alias only
        for rec in self.ingestion.get("registry", []):
            if rec.get("sha256") == sha:
                aliases = self.state.setdefault("aliases", {}).setdefault(rec["document_id"], [])
                if src.name not in aliases:
                    aliases.append(src.name)
                self.save()
                return {
                    "status": "duplicate_alias",
                    "decision": "identical_content_same_sha256_keep_alias_only",
                    "document_id": rec["document_id"],
                    "existing_version": rec.get("version_id"),
                    "existing_path": rec.get("path"),
                    "alias": src.name,
                    "sha256": sha,
                    "message": "Identical content already exists. No new document or judgment was created; the filename is kept as an alias.",
                }
        # new content for an existing document_id -> new immutable version
        if document_id:
            versions = [d for d in self.client_documents() if d["document_id"] == document_id]
            if versions and all(d["matter_id"] != matter_id for d in versions):
                raise AccessDenied(f"Document {document_id} belongs to another matter.")
            ver = versions[-1]["version_id"] if versions else "v1"
            new_ver = f"v{int(ver.lstrip('v')) + 1}" if ver.startswith("v") else ver + "-2"
            dest_dir = config.DATA / CLIENTS[matter_id]["folder"] / "incoming"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{document_id}_{new_ver}_{src.name}"
            shutil.copy2(src, dest)
            return {
                "status": "new_version",
                "decision": "different_content_new_immutable_version",
                "document_id": document_id,
                "version_id": new_ver,
                "revision_of": versions[-1]["version_id"] if versions else None,
                "path": config.rel(dest),
                "sha256": sha,
                "message": "Different bytes were detected; a new version is recorded and old links still open old versions.",
            }
        return {
            "status": "new_document",
            "decision": "new_content_new_document",
            "alias": src.name,
            "sha256": sha,
            "message": "New content with no matching document ID. Register it through process_documents before indexing it.",
        }


def selected_versions_for(matter_id: str) -> dict[str, str]:
    """Active versions of a matter's documents, used in cache keys."""
    path = config.INGEST_DIR / "client_state.json"
    if not path.exists():
        return {}
    state = read_json(path)
    return dict(state.get("matters", {}).get(matter_id, {}).get("active_versions", {}))

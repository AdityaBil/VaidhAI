"""Generate source-linked meeting minutes from predicted semantic roles.

Uses only predicted roles and transcript text. Missing assignees/deadlines stay
"not stated"; tentative suggestions are not turned into actions; later decisions
can reject, defer or revise an earlier suggestion/decision.
"""
from __future__ import annotations

import re
from typing import Any

from . import config
from .utils import read_jsonl

DATE_WORDS = r"(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})"
BY_DATE_RE = re.compile(rf"\bby\s+({DATE_WORDS})", re.I)
BY_WEEKDAY_RE = re.compile(r"\bby\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|next week)\b", re.I)
NO_DEADLINE_RE = re.compile(r"\b(?:not set a (?:calendar )?deadline|no (?:agreed )?deadline|have not (?:set|agreed)[^.]{0,30}deadline|without a deadline)\b", re.I)
NO_ASSIGNEE_RE = re.compile(r"\b(?:not assigned|unassigned|someone to|we have not assigned|no one is authorised|no one is authorized|need someone|not been assigned)\b", re.I)
TENTATIVE_RE = re.compile(r"\b(?:could we|should we|might|maybe|suggest(?:ion)?|propos(?:e|al)|for discussion|tentative|not a commitment)\b", re.I)
NEGATED_DECISION_RE = re.compile(r"\b(?:not agreed|not approving|do not approve|reject(?:ed|s)?|no longer|will not|not authorised|not authorized|cancelled|canceled|withdraw|keep (?:it|any draft|the proposal)? ?(?:pending|for review)|until the evidence)\b", re.I)
DEFERRED_RE = re.compile(r"\b(?:pending|until|defer(?:red)?|await(?:ing)?|for review)\b", re.I)
ACCEPT_RE = re.compile(r"\b(?:agreed|accept(?:ed)?|approved|decision:)\b", re.I)


def _assignee_for(action: dict[str, Any], turn_spans: list[dict[str, Any]]) -> str:
    text = action["text"]
    if NO_ASSIGNEE_RE.search(text):
        return "not stated"
    # explicit addressed person, e.g. "Arjun, please prepare ..."
    m = re.match(r"^\s*([A-Z][a-zA-Z]+)\s*,", text)
    if m and m.group(1) != action.get("speaker"):
        return m.group(1)
    # "Please [Name] ..." or "[Name] will ..."
    m = re.search(r"\b([A-Z][a-zA-Z]+),\s*please\b", text)
    if m:
        return m.group(1)
    if re.search(r"\bI will\b|\bI'll\b|\bI accept\b|\bI am\b|\bI shall\b", text, re.I):
        return action.get("speaker") or "not stated"
    # same-turn "I will" action spoken by the same speaker
    for t in turn_spans:
        if t is action:
            continue
        if re.search(r"\bI will\b|\bI'll\b", t["text"], re.I) and t.get("speaker") == action.get("speaker") and t["role"] == "ACTION_ITEM":
            return action.get("speaker") or "not stated"
    return "not stated"


def _deadline_for(action: dict[str, Any], turn_all: list[dict[str, Any]], all_actions: list[dict[str, Any]]) -> tuple[str, str]:
    """Return (deadline_display, deadline_span_id)."""
    if NO_DEADLINE_RE.search(action["text"]):
        return "not stated", ""
    m = BY_DATE_RE.search(action["text"])
    if m:
        return m.group(1), action["span_id"]
    m = BY_WEEKDAY_RE.search(action["text"])
    if m:
        return f"{m.group(1)} (relative date stated in transcript; not converted to calendar date)", action["span_id"]
    # Look for a predicted DEADLINE span in the same turn
    for t in turn_all:
        if t is action:
            continue
        if t["role"] == "DEADLINE" and t.get("turn_id") == action.get("turn_id"):
            if NO_DEADLINE_RE.search(t["text"]):
                return "not stated", ""
            dm = BY_DATE_RE.search(t["text"])
            if dm:
                return dm.group(1), t["span_id"]
            return t["text"].strip(), t["span_id"]
    # Look at adjacent deadline-role spans in the same turn (before or after)
    return "not stated", ""


def _reject_relation(suggestion: dict[str, Any], decisions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find a later decision that rejects or defers an earlier tentative suggestion/decision."""
    stop = {
        "the", "a", "an", "to", "we", "that", "is", "it", "of", "and", "for", "in", "on",
        "not", "no", "will", "would", "could", "should", "have", "has", "had", "been", "are",
        "with", "by", "this", "our", "any", "be", "as", "do", "does", "also", "keep", "send",
        "sent", "make", "made", "short", "note", "from", "them", "they", "their", "or", "if",
        "must", "can", "into", "over", "after", "only", "both", "one", "two", "at", "its",
    }
    s_turn = suggestion.get("turn_id") or ""
    s_text = suggestion["text"].lower()
    s_words = {w for w in re.findall(r"[a-z]+", s_text) if len(w) >= 3} - stop
    is_proposal = (
        suggestion.get("role") == "RECOMMENDATION"
        or bool(TENTATIVE_RE.search(suggestion["text"]))
        or "demand letter" in s_text
    )
    for d in decisions:
        if d["span_id"] == suggestion["span_id"]:
            continue
        if (d.get("turn_id") or "") < s_turn and d.get("offset_start", 0) < suggestion.get("offset_start", 0):
            continue
        d_text = d["text"].lower()
        if NEGATED_DECISION_RE.search(d["text"]) or DEFERRED_RE.search(d["text"]):
            d_words = {w for w in re.findall(r"[a-z]+", d_text) if len(w) >= 3} - stop
            key_overlap = s_words & d_words
            explicit_ref = is_proposal and (
                ("demand letter" in s_text and "demand letter" in d_text)
                or (
                    any(k in d_text for k in ("suggest", "proposal", "tentative"))
                    and bool(key_overlap)
                )
            )
            # Require at least 2 substantive shared content words (or an explicit proposal/demand-letter match)
            # so unrelated actions/suggestions are not wrongly linked to a later rejection.
            if len(key_overlap) >= 2 or explicit_ref:
                return {
                    "decision_span_id": d["span_id"],
                    "decision_turn_id": d.get("turn_id"),
                    "decision_text": d["text"],
                    "relation": "rejected_or_deferred_by_later_decision",
                    "kind": "deferred_for_review" if DEFERRED_RE.search(d["text"]) and not re.search(r"not agreed|not approving|will not", d["text"], re.I) else "rejected_not_agreed",
                }
    return None


def generate_minutes(meeting_row: dict[str, Any], predicted_spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Turn predicted roles into structured, source-linked minutes."""
    spans = [dict(p) for p in predicted_spans]
    by_turn: dict[str, list[dict[str, Any]]] = {}
    for s in spans:
        by_turn.setdefault(s["turn_id"], []).append(s)

    actions_pred = [s for s in spans if s["role"] == "ACTION_ITEM"]
    decisions = [s for s in spans if s["role"] == "DECISION"]

    def cite(s: dict[str, Any]) -> dict[str, Any]:
        return {
            "span_id": s["span_id"], "turn_id": s["turn_id"], "speaker": s.get("speaker"),
            "quote": s["text"], "offset_start": s["offset_start"], "offset_end": s["offset_end"],
            "predicted_role": s["role"], "confidence": s.get("confidence"),
        }

    minutes: dict[str, Any] = {
        "meeting_id": meeting_row["meeting_id"],
        "meeting_date": meeting_row.get("meeting_date"),
        "source_file": meeting_row.get("source_file"),
        "matter_id": meeting_row.get("matter_id"),
        "generated_from": "predicted roles of the fine-tuned meeting model",
        "disclaimer": (
            "Synthetic assessment meeting. Minutes are generated from predicted semantic roles, not from gold labels. "
            "Statements are party/team statements, not court findings; unresolved fields stay 'not stated'."
        ),
        "sections": {
            "statements": [],
            "decisions": [],
            "actions": [],
            "suggestions": [],
            "open_questions": [],
            "risks": [],
            "scheduled_events": [],
            "deadlines": [],
            "required_documents_and_status": [],
            "legal_references": [],
            "legal_interpretations": [],
        },
        "counts_by_predicted_role": {},
        "low_confidence_spans": [],
    }
    for s in spans:
        minutes["counts_by_predicted_role"][s["role"]] = minutes["counts_by_predicted_role"].get(s["role"], 0) + 1
        if s.get("confidence") is not None and s["confidence"] < 0.5:
            minutes["low_confidence_spans"].append({
                "span_id": s["span_id"], "text": s["text"], "predicted_role": s["role"], "confidence": s["confidence"],
            })

    # Statements / documents / legal
    for s in spans:
        if s["role"] == "FACT":
            minutes["sections"]["statements"].append({**cite(s), "kind": "reported_fact_or_assertion", "note": "A reported assertion; not independently verified."})
        elif s["role"] == "DOCUMENT_STATUS":
            minutes["sections"]["statements"].append({**cite(s), "kind": "document_status", "note": "Concerns existence, condition, version or access of a document."})
            minutes["sections"]["required_documents_and_status"].append({**cite(s), "note": "Document/evidence status or gap stated in the meeting."})
        elif s["role"] == "LEGAL_REFERENCE":
            minutes["sections"]["statements"].append({**cite(s), "kind": "legal_reference"})
            minutes["sections"]["legal_references"].append(cite(s))
        elif s["role"] == "LEGAL_INTERPRETATION":
            minutes["sections"]["statements"].append({**cite(s), "kind": "legal_interpretation", "note": "A speaker's provisional view, not a court ruling."})
            minutes["sections"]["legal_interpretations"].append(cite(s))
        elif s["role"] == "OPEN_QUESTION":
            minutes["sections"]["open_questions"].append(cite(s))
        elif s["role"] == "RISK":
            minutes["sections"]["risks"].append(cite(s))
        elif s["role"] == "SCHEDULED_EVENT":
            minutes["sections"]["scheduled_events"].append({**cite(s), "when": (BY_DATE_RE.search(s["text"]).group(1) if BY_DATE_RE.search(s["text"]) else "not stated")})
        elif s["role"] == "DEADLINE":
            if NO_DEADLINE_RE.search(s["text"]):
                minutes["sections"]["deadlines"].append({**cite(s), "value": "not stated", "note": "No agreed date."})
            else:
                dm = BY_DATE_RE.search(s["text"])
                minutes["sections"]["deadlines"].append({**cite(s), "value": dm.group(1) if dm else s["text"].strip()})

    # Suggestions / recommendations: never convert to actions
    for s in spans:
        if s["role"] == "RECOMMENDATION":
            rel = _reject_relation(s, decisions)
            status = "tentative_suggestion_no_commitment"
            note = "Proposed approach or tentative suggestion; not recorded as an agreed action."
            if rel and rel["kind"] == "rejected_not_agreed":
                status = "not_approved_rejected_by_later_decision"
                note = "A later decision did not agree to this proposal. It is not an active task."
            elif rel and rel["kind"] == "deferred_for_review":
                status = "deferred_for_review_by_later_decision"
                note = "A later decision kept this for review; it is not an active task."
            elif TENTATIVE_RE.search(s["text"]):
                note = "Tentative suggestion for discussion; no commitment was recorded."
            minutes["sections"]["suggestions"].append({
                **cite(s), "assignee": "not stated", "deadline": "not stated", "status": status, "note": note,
                "related_decision": rel,
            })

    # Decisions: keep accepted, rejected and deferred decisions distinct
    for s in spans:
        if s["role"] == "DECISION":
            text = s["text"]
            if NEGATED_DECISION_RE.search(text):
                kind = "negative_or_deferred_decision"
                note = "Records that a proposal was not agreed, not approved, or kept pending for review."
            else:
                kind = "decision_recorded"
                note = "Choice recorded in the meeting; hypothetical or rejected ideas are not included."
            related_suggestion = None
            for sug in minutes["sections"]["suggestions"]:
                if sug.get("related_decision") and sug["related_decision"]["decision_span_id"] == s["span_id"]:
                    related_suggestion = {"span_id": sug["span_id"], "text": sug["quote"]}
                    break
            if related_suggestion is None and NEGATED_DECISION_RE.search(text):
                # link by shared content words with earlier suggestions
                for sug in minutes["sections"]["suggestions"]:
                    if sug.get("offset_start", 0) > s.get("offset_start", 0):
                        continue
                    sw = set(re.findall(r"[a-z]+", sug["quote"].lower()))
                    dw = set(re.findall(r"[a-z]+", text.lower()))
                    if len((sw & dw) - {"the", "a", "to", "we", "that", "is", "it", "of", "and", "for", "not", "will"}) >= 2:
                        related_suggestion = {"span_id": sug["span_id"], "text": sug["quote"]}
                        sug["status"] = "not_approved_rejected_by_later_decision"
                        sug["related_decision"] = {
                            "decision_span_id": s["span_id"], "decision_turn_id": s["turn_id"],
                            "decision_text": text, "relation": "rejected_or_deferred_by_later_decision",
                            "kind": "rejected_not_agreed" if re.search(r"not agreed|not approving|will not", text, re.I) else "deferred_for_review",
                        }
                        break
            minutes["sections"]["decisions"].append({
                **cite(s), "kind": kind, "note": note, "related_suggestion": related_suggestion,
            })

    # Actions: assignee and deadline only when stated
    for s in actions_pred:
        assignee = _assignee_for(s, by_turn.get(s["turn_id"], []))
        deadline, deadline_span = _deadline_for(s, by_turn.get(s["turn_id"], []), actions_pred)
        note_parts = []
        if assignee == "not stated":
            note_parts.append("Assignee not stated; chair is not assumed to own the action.")
        if deadline == "not stated":
            note_parts.append("Deadline not stated.")
        # An action may be cancelled/rejected by a later decision mentioning the same subject
        rel = _reject_relation(s, decisions)
        status = "active_action_from_predicted_role"
        if rel and rel["kind"] == "rejected_not_agreed":
            status = "not_authorised_or_cancelled_by_later_decision"
            note_parts.append("A later decision did not authorise or cancelled this work; do not treat it as active.")
        minutes["sections"]["actions"].append({
            **cite(s), "assignee": assignee, "deadline": deadline, "deadline_span_id": deadline_span,
            "status": status, "note": " ".join(note_parts), "related_decision": rel,
        })

    # Deduplicate adjacent repeated action text (e.g., "I accept that action." is an acceptance, not a new task)
    cleaned_actions = []
    for a in minutes["sections"]["actions"]:
        if re.search(r"\baccept that action\b", a["quote"], re.I) and len(a["quote"].split()) <= 8:
            a["status"] = "acceptance_of_earlier_action"
            a["note"] = (a["note"] + " Acceptance of a prior action, not a separate task.").strip()
        cleaned_actions.append(a)
    minutes["sections"]["actions"] = cleaned_actions

    # Order sections by transcript offset
    for key, items in minutes["sections"].items():
        items.sort(key=lambda x: x.get("offset_start", 0))
    return minutes


def render_minutes_markdown(minutes: dict[str, Any]) -> str:
    lines = [f"# Minutes — {minutes['meeting_id']}", "", f"*{minutes['disclaimer']}*", ""]
    labels = [
        ("decisions", "Decisions (including deferred / not agreed)"),
        ("actions", "Actions (assignee and deadline only when stated)"),
        ("suggestions", "Tentative suggestions / recommendations"),
        ("statements", "Statements, document status and legal points"),
        ("open_questions", "Open questions"),
        ("risks", "Risks"),
        ("scheduled_events", "Scheduled events"),
        ("deadlines", "Deadlines"),
    ]
    for key, title in labels:
        items = minutes["sections"].get(key, [])
        if not items:
            continue
        lines.append(f"## {title}")
        for it in items:
            extra = []
            if key == "actions":
                extra.append(f"Assignee: {it.get('assignee')}")
                extra.append(f"Deadline: {it.get('deadline')}")
                extra.append(f"Status: {it.get('status')}")
            elif key == "suggestions":
                extra.append(f"Status: {it.get('status')}")
            quote = it.get("quote", "")
            lines.append(f"- **{it.get('speaker')}** (turn {it.get('turn_id')}, span {it.get('span_id')}, offsets "
                         f"{it.get('offset_start')}–{it.get('offset_end')}, conf {it.get('confidence')}): \"{quote}\""
                         + (" — " + "; ".join(extra) if extra else ""))
        lines.append("")
    return "\n".join(lines)


def client_a_row() -> dict[str, Any]:
    """Return Client A's private meeting annotation row (audio-free transcript metadata + span boundaries)."""
    for row in read_jsonl(config.MEETINGS_DIR / "public_eval.jsonl"):
        if row["meeting_id"] == "matter-a-meeting":
            return row
    raise FileNotFoundError("Client A meeting not found in public_eval.jsonl")

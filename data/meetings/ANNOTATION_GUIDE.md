# Annotation guide

Assign exactly ONE primary role to each meaningful span. Use context to decide whether a suggestion became a commitment, not simply the tense or keywords. Segment independent roles where practical; leave dependent supporting phrases attached to the dominant role. Never classify the entire meeting as a single role.

| ID | Label | Inclusion rule | Boundary / exclusion |
|---:|---|---|---|
| 0 | OTHER | Greetings, acknowledgements, procedural filler, meta-commentary, and unknown scheduling/assignment fields without an actual deadline or substantive action | Do not use for a material factual assertion or an actual decision. |
| 1 | FACT | A reported circumstance, event, assertion, allegation, conflicting account, or uncertain factual observation about the matter | A claim is not necessarily true. Evidence availability/completeness is DOCUMENT_STATUS; legal meaning is LEGAL_INTERPRETATION. |
| 2 | LEGAL_REFERENCE | A named legal authority such as an Act, provision or judgment cited or identified for research | A statement about its legal effect is LEGAL_INTERPRETATION. A contract's contents are not a statutory reference. |
| 3 | LEGAL_INTERPRETATION | Speaker's provisional or concluded explanation of the legal meaning, effect or applicability of terms/rules | A question seeking an explanation is OPEN_QUESTION; a suggested next step is RECOMMENDATION. |
| 4 | DOCUMENT_STATUS | Existence, absence, condition, version, completeness, access or provenance of a document/evidence artifact | What a document reports about the dispute generally belongs to FACT; an instruction to retrieve it is ACTION_ITEM or RECOMMENDATION. |
| 5 | ACTION_ITEM | Work expressly assigned, accepted or committed, including communications, requests, collection and updates | A mere suggestion or unaccepted offer is RECOMMENDATION; a time boundary is a separate DEADLINE span if separable. |
| 6 | DECISION | Choice concluded, accepted, rejected, deferred, changed or cancelled at that moment | An executable task resulting from a decision is ACTION_ITEM. A previously agreed task can later be cancelled. |
| 7 | RECOMMENDATION | Proposed action, preference or suggested approach with no commitment yet | A question requesting information is OPEN_QUESTION rather than RECOMMENDATION. |
| 8 | OPEN_QUESTION | A substantive unresolved inquiry or request for information (including legal issues) | A question whose function is to propose an action is RECOMMENDATION. |
| 9 | RISK | Potential adverse outcome, including procedural, evidentiary, financial or practical consequences | A historical harm or allegation is FACT. Do not label mere uncertainty as RISK without an adverse consequence. |
| 10 | SCHEDULED_EVENT | Specific appointment, hearing, inspection or meeting that has been booked, confirmed or scheduled | A suggested meeting is RECOMMENDATION; committing to arrange one is ACTION_ITEM until booked. |
| 11 | DEADLINE | Agreed or imposed time limit or dated delivery/performance commitment, including revised dates | An historical date is FACT; a proposed date is RECOMMENDATION; the date of a confirmed meeting belongs to SCHEDULED_EVENT. Missing dates are not deadlines. |

## Examples
- “Could we request the signed deed?” → RECOMMENDATION (proposal)
- “Who has the signed deed?” → OPEN_QUESTION (information)
- “The signed deed is missing.” → DOCUMENT_STATUS (availability)
- “The deed says the purchase price was ₹8 lakh.” → FACT (content)
- “I'll request the original deed” → ACTION_ITEM; “by Friday.” → DEADLINE (separate span)
- “The appointment is confirmed for Friday at 11 a.m.” → SCHEDULED_EVENT (one span)
- “We will not send that letter.” → DECISION when resolving a prior proposal, or ACTION_ITEM when expressing a personal agreed undertaking; read surrounding turns.
- “There is no agreed date.” → OTHER (no actual due date)
- “In my view the release language is narrower than the claim.” → LEGAL_INTERPRETATION (attributed view)
- “If the only original is destroyed, we may lose the ability to substantiate the date.” → RISK (adverse consequence)
- “The client says payment was made, but the bank summary says none was received.” → FACT (two reported assertions, may remain compound; their conflict is a relation, not a thirteenth label).

The label describes what is said, not whether the proposition is factually or legally correct. In downstream minutes preserve speakers, source quotations, unresolved fields and later cancellation/revision. Do not convert hypothetical, rejected or deferred ideas into active tasks. Date normalization, linking facts, notification logic and action ownership are downstream structured attributes, not additional role labels.

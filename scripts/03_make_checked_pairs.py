"""Create the manually checked Task 3 relevance pairs from train cases only.

Every row is one (question, passage, label). Passages are exact chunks from
artifacts/corpus/chunks.jsonl (document IDs and offsets preserved). Labels and
reasons were checked by reading the source passages in context. Validation
families are held out completely before training.

Excluded up front:
  * public_eval / shared_public_reference cases and all reference passages
  * family-a330c08ff684ecce (its train record quotes text overlapping the public
    reference passages with 12-gram overlap)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vaidh import config
from vaidh.utils import read_jsonl, write_json, write_jsonl

EXCLUDED_FAMILIES = {"family-a330c08ff684ecce"}
EXCLUDED_SPLITS = {"public_eval", "shared_public_reference"}

# (question_id, question, family, split, [(chunk_suffix, label, hard_negative, reason), ...])
QUESTION_SPECS = [
    # ---------------- TRAIN FAMILIES ----------------
    # F1: Deep Industries Ltd. v ONGC (sc-2a0201a6338e4e2f) - arbitration / Article 227
    ("TR01", "When will a High Court interfere under Article 227 with an order passed in arbitration proceedings?",
     "family-deep-industries-ar227", "train", [
        ("c016", 1, False, "Directly states the Article 227 standard: interference is restricted to orders patently lacking inherent jurisdiction."),
        ("c010", 1, False, "States the Article 227 power may be exercised in cases of patent lack of jurisdiction."),
        ("c012", 0, True, "Quotes Section 5 and Section 37 appealable orders; shares arbitration/court words but does not state the Article 227 standard."),
        ("c003", 0, False, "Factual history of the claim petition, blacklisting and Section 16 application; not about the Article 227 standard."),
     ]),
    ("TR02", "What happens to a challenge under Section 16 of the Arbitration Act when the tribunal dismisses it before the final award?",
     "family-deep-industries-ar227", "train", [
        ("c029", 1, False, "Holds that the challenge to dismissal of the Section 16 application must await the final award and may be raised under Section 34."),
        ("c024", 1, False, "Explains that a party without a Section 37 appeal must wait until the award is passed and can use Section 34."),
        ("c006", 0, True, "Discusses the Section 17 stay and Sections 5/37; same arbitration jurisdiction words but not the timing of a Section 16 challenge."),
        ("c011", 0, False, "Sets out Section 5 and Section 37 text and the stay dispute; not about challenging a Section 16 order."),
     ]),
    # F2: Bhawarlal Bhandari v Universal Heavy Mechanical Lifting (sc-52db978f071281c1)
    ("TR03", "Can an executing court reopen an award decree on the ground that the arbitrator filed the award after the limitation period?",
     "family-bhawarlal-award-execution", "train", [
        ("c011", 1, False, "Explains that whether the award was filed by the arbitrator or at the decree-holder's instance is a mixed question of law and fact and cannot make the decree a nullity."),
        ("c005", 1, False, "Records the holding that the executing court had no jurisdiction to go behind the decree and that limitation was a mixed question of law and fact."),
        ("c004", 0, True, "Narrates the Section 47 objection and filing dates; shares award/limitation words but does not decide whether the executing court can reopen the decree."),
        ("c002", 0, False, "Procedural history of the remand order; not the rule on execution."),
     ]),
    ("TR04", "What step was available to a party served with notice of an award filed in court before the award was made a rule of the court?",
     "family-bhawarlal-award-execution", "train", [
        ("c009", 1, False, "Shows that despite service of notice the party filed no objection under Section 30 before the award was made rule of the court."),
        ("c002", 0, True, "About Section 47 objections raised later in execution; shares objections/award/decree words but concerns execution, not the filing stage."),
        ("c006", 0, False, "Counsel's contention on limitation and jurisdiction in execution; not about challenging the award at the notice stage."),
        ("c005", 0, False, "Execution-stage argument on going behind the decree; answers a different issue."),
     ]),
    # F3: Ram Saran Lall v Domini Kuer (sc-053834f2b5372087) - registration/sale completion
    ("TR05", "When is a sale of immovable property completed if the sale deed is required to be registered?",
     "family-ram-saran-registration-sale", "train", [
        ("c013", 1, False, "States a sale required to be registered is not complete until registration is complete, and Section 47 does not change that."),
        ("c002", 1, False, "Headnote holding that the sale was completed only when registration was complete; Section 47 only lets the deed operate from an earlier date."),
        ("c022", 0, True, "Quotes Section 61(2) on registration being deemed complete; shares registration-completion words but addresses the registering officer's duty, not sale completion."),
        ("c019", 0, False, "Discusses whether Transfer of Property Act or Mohammedan law governs sale; does not state when registration completes a sale."),
     ]),
    ("TR06", "Does Section 47 of the Registration Act make a registered sale deed effective from its execution date for deciding whether a pre-emption demand was timely?",
     "family-ram-saran-registration-sale", "train", [
        ("c014", 1, False, "Rejects the argument that Section 47 makes the sale complete on the execution date and applies the registration-completion view."),
        ("c013", 1, False, "Explains Section 47 only permits operation from an earlier date and does not make the sale complete earlier."),
        ("c010", 0, True, "Summarises the High Court's registration-completion view and the appellant's Section 47 argument; shares s.47/pre-emption words but is party argument, not the holding."),
        ("c008", 0, False, "Background on the pre-emption suit and demand requirements; not about the effect of Section 47."),
     ]),
    # F4: Hari Chand v Daulat Ram (sc-42b9b347d56b24dd) - adverse possession / encroachment
    ("TR07", "How did the court assess whether the disputed wall and khaprail were more than 12 years old?",
     "family-hari-chand-adverse-possession", "train", [
        ("c023", 1, False, "Relies on the defendant's evidence and the Amin report to find the wall existed about 28 years and faulted the lower appellate court for ignoring it."),
        ("c024", 1, False, "Finds from the witnesses that the wall with khaprail existed about 28 years and was not a recent construction."),
        ("c003", 0, True, "Procedural summary saying the lower court found the respondent failed to prove 12 years; shares the exact phrase but does not give the evidence assessment."),
        ("c008", 0, False, "Pleaded facts about the sale deed and alleged encroachment; not about the age of the wall."),
     ]),
    ("TR08", "What was the plaintiff's pleaded case about how and when the defendant encroached on his land?",
     "family-hari-chand-adverse-possession", "train", [
        ("c009", 1, False, "Sets out the plaintiff's allegation that during his absence the defendant raised a low mud wall and khaprail in May 1961."),
        ("c008", 1, False, "Pleads the purchase, the compound wall and the defendant's alleged encroachment during the plaintiff's absence."),
        ("c022", 0, True, "Trial court's assessment of evidence that the wall was 25-30 years old; shares encroachment/wall words but is the defence-side finding, not the plaintiff's pleading."),
        ("c004", 0, False, "About the review application and partition deed; unrelated to the encroachment pleading."),
     ]),
    # F5: Parminder Singh v New India Assurance (sc-e821279055922c34) - motor accident compensation
    ("TR09", "What rule applies when the driver of the offending vehicle did not hold a valid driving licence?",
     "family-parminder-motor-compensation", "train", [
        ("c019", 1, False, "States the 'pay and recover' principle: the insurer pays the victim and recovers from the owner when the driver lacks a valid licence."),
        ("c006", 0, True, "Records that the MACT found invalid licences and absolved the insurer; shares the licence issue but does not state the pay-and-recover rule."),
        ("c004", 0, False, "The insurer's plea about invalid licences; only a pleading, not the legal rule."),
        ("c005", 0, False, "MACT's compensation arithmetic and notional income; unrelated to the licence rule."),
     ]),
    ("TR10", "How does permanent disability affect a claimant's future earning capacity when compensation is assessed?",
     "family-parminder-motor-compensation", "train", [
        ("c012", 1, False, "Sets out the three-step approach to whether permanent disability affects actual earning capacity."),
        ("c014", 1, False, "Explains limited awards for loss of future earning capacity where a claimant continues in service or is shifted to a lesser post."),
        ("c005", 0, True, "Case-specific arithmetic using a 75% functional disability and multiplier 18; shares disability/compensation words but not the legal approach."),
        ("c002", 0, False, "Background facts of the road accident; unrelated to the assessment method."),
     ]),
    # F6: United Bank of India v Naresh Kumar (sc-12cb93e0f0bcbd28) - signing/verifying plaint
    ("TR11", "Can a bank's suit be dismissed because the plaint was signed by an officer without a formal letter of authority?",
     "family-united-bank-plaint-signing", "train", [
        ("c007", 1, False, "Holds that procedural defects in signing should not defeat a just cause and frames the question as whether the plaint was duly signed by a competent person."),
        ("c008", 1, False, "Explains Order 6 Rule 14 with Order 29 Rule 1: an officer can sign for a company and a formal letter of authority is not always needed."),
        ("c009", 1, False, "Holds that an officer may sign by virtue of office and the corporation can ratify the signing."),
        ("c005", 0, True, "Trial court findings on the loan amount and guarantors' liability; shares bank/suit/respondent words but addresses a different issue."),
     ]),
    ("TR12", "What did the trial court decide about the guarantors' liability in the bank's recovery suit?",
     "family-united-bank-plaint-signing", "train", [
        ("c003", 1, False, "Records the guarantor's plea that her guarantee was limited to Rs 50,000 and the issues framed on the loan and guarantee."),
        ("c005", 1, False, "States the trial court held respondent no.3 not liable and respondent no.2 liable for Rs 55,699.20 plus interest, and dismissed the suit on issue 1."),
        ("c007", 0, True, "Appeal posture on whether the plaint was duly signed; shares bank/suit/courts words but not guarantor liability."),
        ("c010", 0, False, "Law on ratification of the officer's signature; unrelated to guarantor liability."),
     ]),
    # F7: A-One Granites v State of U.P. (sc-dc50696b7d88392f) - mining lease regrant, Rule 72
    ("TR13", "Why does Rule 72 require the District Officer to notify an area that is available for regrant of a mining lease?",
     "family-aone-granites-mining-regrant", "train", [
        ("c028", 1, False, "Explains the object of Rule 72 is transparency and preventing under-hand dealing by notifying the public."),
        ("c030", 1, False, "Explains that not following Rule 72 can lead to favouritism, bias and corruption, which the rule is designed to prevent."),
        ("c021", 0, True, "Sets out the amended Rule 72 notice and application periods; shares Rule 72 words but describes procedure, not why notification is required."),
        ("c019", 0, False, "Describes royalty, dead rent and the insertion of Rule 72; unrelated to the purpose of notification."),
     ]),
    ("TR14", "Does Rule 72 apply where the area was earlier held under an auction/tender lease under Chapter IV and later brought under the normal grant procedure?",
     "family-aone-granites-mining-regrant", "train", [
        ("c032", 1, False, "Rejects the argument that Rule 72 cannot apply because the area was earlier held under auction/tender under Chapter IV, noting the area was brought under Chapter II procedure."),
        ("c013", 0, True, "Records a submission that Rule 72 applies to regrant irrespective of earlier Chapter II or IV grant; it is argument, not the court's holding."),
        ("c020", 0, False, "Quotes Rule 72(1)-(2) notice procedure; not about Chapter IV applicability."),
        ("c028", 0, False, "Explains the general transparency object of Rule 72; not the Chapter IV question."),
     ]),
    # F8: Karnal Distillery v State of Haryana (sc-1de9278f634d1c5c) - excise licence cancellation
    ("TR15", "Can the Excise Commissioner cancel a licence because the licensee failed to pay a penalty imposed under Section 80(2)?",
     "family-karnal-distillery-licence", "train", [
        ("c020", 1, False, "Holds the grounds for cancellation are in Section 36(a)-(g), default in paying a penalty is absent, and the Commissioner could not cancel for that default."),
        ("c021", 1, False, "Rejects the argument that Section 80 allows a fine in lieu of cancellation; holds the cancellation orders were not authorised by law."),
        ("c002", 0, True, "Narrates the penalty order, writ petition and notice; shares penalty/cancellation words but is factual history."),
        ("c012", 0, False, "History of the High Court order on recovery of penalty as arrears; not the cancellation power."),
     ]),
    ("TR16", "Why was a penalty imposed with a threat of licence cancellation held impermissible?",
     "family-karnal-distillery-licence", "train", [
        ("c005", 1, False, "Holds Section 80(2) does not authorise a conditional order and a penalty by threat of cancellation is not permissible."),
        ("c006", 1, False, "Rejects the contention that Section 80(2) permits a fine in lieu of cancellation effective in default."),
        ("c011", 0, True, "Quotes the Commissioner's order imposing the penalty; shares penalty/licence words but is the order under challenge, not the reasoning."),
        ("c003", 0, False, "Recounts the notice and the company's default; background facts only."),
     ]),
    # ---------------- HELD-OUT VALIDATION FAMILIES ----------------
    # V1: Aftaruddin v Ramkrishna Datta (sc-b8b6ca73bc64df23) - under-raiyat transfer bar
    ("VAL01", "Can an under-raiyat transfer his land rights under Section 108 of the Tripura Land Revenue and Land Reforms Act?",
     "family-aftaruddin-under-raiyat", "validation", [
        ("c005", 1, False, "Reads Section 108 as prohibiting an under-raiyat from transferring his interest and explaining the protective purpose."),
        ("c004", 1, False, "Defines under-raiyat and quotes Section 108(1) stating the interest is heritable but not transferable."),
        ("c003", 0, True, "Recounts the parties' contentions including the Section 108 bar; shares the exact provision but is pleading/ procedural history, not the rule."),
        ("c008", 0, False, "Concerns the second appeal's jurisdiction and fraud by other parties; not the transfer bar."),
     ]),
    ("VAL02", "Was the High Court correct to set aside the concurrent finding of fact in the second appeal?",
     "family-aftaruddin-under-raiyat", "validation", [
        ("c008", 1, False, "Holds the High Court exceeded its jurisdiction in setting aside a concurrent finding without a substantial question of law."),
        ("c003", 1, False, "Shows the High Court set aside the concurrent finding as perverse; relevant to the second-appeal issue."),
        ("c006", 0, True, "Holds that describing the seller as a raiyat cannot validate the sale; shares sale deed/raiyat words but a different issue."),
        ("c002", 0, False, "Chain of sale deeds and revenue record background; unrelated to the second-appeal power."),
     ]),
    # V2: Union of India v Anup Kumar Roy (sc-63668197c74aa708) - pay upgradation memorandum
    ("VAL03", "Who was entitled to the upgraded pay scales under the Memorandum dated 25 February 1999?",
     "family-anup-roy-pay-upgradation", "validation", [
        ("c005", 1, False, "Quotes Clause 2(i): upgraded scales apply to Government employees currently in service of Prasar Bharati, not all past employees."),
        ("c008", 1, False, "Holds the respondent was not entitled because the words require those working in or currently in service of Prasar Bharati."),
        ("c002", 0, True, "Recounts the voluntary retirement date, CAT application and the appellant's stand; shares memorandum/benefits words but is factual history."),
        ("c006", 0, False, "Deals with recovery of benefits, undertakings and effective dates; related to the memo but not who is eligible."),
     ]),
    ("VAL04", "What error did the Guwahati Bench of the Central Administrative Tribunal make after noting earlier Tribunal decisions?",
     "family-anup-roy-pay-upgradation", "validation", [
        ("c003", 1, False, "States the Tribunal noted the earlier Principal Bench decision was binding and then abruptly held the applicant entitled."),
        ("c008", 1, False, "Criticises the Tribunal for calling the coordinate bench view binding yet giving no reason why the respondent was entitled despite it."),
        ("c004", 0, True, "Records the parties' arguments about existing incumbents and voluntary retirement; shares memorandum/benefits words but is not the Tribunal's error."),
        ("c002", 0, False, "Background facts about Prasar Bharati and the CAT application."),
     ]),
]


def main() -> None:
    chunks = {c["chunk_id"]: c for c in read_jsonl(config.CORPUS_DIR / "chunks.jsonl")}
    docs = {d["document_id"]: d for d in read_jsonl(config.CORPUS_DOCS)}
    splits = {s["document_id"]: s for s in read_jsonl(config.CORPUS_SPLITS)}
    refs = read_jsonl(config.REFERENCES_PATH)
    ref_doc_ids = {p["document_id"] for r in refs for p in r["relevant_passages"]}
    ref_ngrams: set[tuple[str, ...]] = set()
    for r in refs:
        for p in r["relevant_passages"]:
            w = re.findall(r"[a-z0-9]+", p["exact_text"].lower())
            ref_ngrams.update(tuple(w[i:i + 12]) for i in range(max(0, len(w) - 11)))

    # Resolve chunk suffixes from each question's source document.
    doc_for_family_suffix = {
        ("TR01", "c016"): "sc-2a0201a6338e4e2f", ("TR01", "c010"): "sc-2a0201a6338e4e2f", ("TR01", "c012"): "sc-2a0201a6338e4e2f", ("TR01", "c003"): "sc-2a0201a6338e4e2f",
        ("TR02", "c029"): "sc-2a0201a6338e4e2f", ("TR02", "c024"): "sc-2a0201a6338e4e2f", ("TR02", "c006"): "sc-2a0201a6338e4e2f", ("TR02", "c011"): "sc-2a0201a6338e4e2f",
        ("TR03", "c011"): "sc-52db978f071281c1", ("TR03", "c005"): "sc-52db978f071281c1", ("TR03", "c004"): "sc-52db978f071281c1", ("TR03", "c002"): "sc-52db978f071281c1",
        ("TR04", "c009"): "sc-52db978f071281c1", ("TR04", "c002"): "sc-52db978f071281c1", ("TR04", "c006"): "sc-52db978f071281c1", ("TR04", "c005"): "sc-52db978f071281c1",
        ("TR05", "c013"): "sc-053834f2b5372087", ("TR05", "c002"): "sc-053834f2b5372087", ("TR05", "c022"): "sc-053834f2b5372087", ("TR05", "c019"): "sc-053834f2b5372087",
        ("TR06", "c014"): "sc-053834f2b5372087", ("TR06", "c013"): "sc-053834f2b5372087", ("TR06", "c010"): "sc-053834f2b5372087", ("TR06", "c008"): "sc-053834f2b5372087",
        ("TR07", "c023"): "sc-42b9b347d56b24dd", ("TR07", "c024"): "sc-42b9b347d56b24dd", ("TR07", "c003"): "sc-42b9b347d56b24dd", ("TR07", "c008"): "sc-42b9b347d56b24dd",
        ("TR08", "c009"): "sc-42b9b347d56b24dd", ("TR08", "c008"): "sc-42b9b347d56b24dd", ("TR08", "c022"): "sc-42b9b347d56b24dd", ("TR08", "c004"): "sc-42b9b347d56b24dd",
        ("TR09", "c019"): "sc-e821279055922c34", ("TR09", "c006"): "sc-e821279055922c34", ("TR09", "c004"): "sc-e821279055922c34", ("TR09", "c005"): "sc-e821279055922c34",
        ("TR10", "c012"): "sc-e821279055922c34", ("TR10", "c014"): "sc-e821279055922c34", ("TR10", "c005"): "sc-e821279055922c34", ("TR10", "c002"): "sc-e821279055922c34",
        ("TR11", "c007"): "sc-12cb93e0f0bcbd28", ("TR11", "c008"): "sc-12cb93e0f0bcbd28", ("TR11", "c009"): "sc-12cb93e0f0bcbd28", ("TR11", "c005"): "sc-12cb93e0f0bcbd28",
        ("TR12", "c003"): "sc-12cb93e0f0bcbd28", ("TR12", "c005"): "sc-12cb93e0f0bcbd28", ("TR12", "c007"): "sc-12cb93e0f0bcbd28", ("TR12", "c010"): "sc-12cb93e0f0bcbd28",
        ("TR13", "c028"): "sc-dc50696b7d88392f", ("TR13", "c030"): "sc-dc50696b7d88392f", ("TR13", "c021"): "sc-dc50696b7d88392f", ("TR13", "c019"): "sc-dc50696b7d88392f",
        ("TR14", "c032"): "sc-dc50696b7d88392f", ("TR14", "c013"): "sc-dc50696b7d88392f", ("TR14", "c020"): "sc-dc50696b7d88392f", ("TR14", "c028"): "sc-dc50696b7d88392f",
        ("TR15", "c020"): "sc-1de9278f634d1c5c", ("TR15", "c021"): "sc-1de9278f634d1c5c", ("TR15", "c002"): "sc-1de9278f634d1c5c", ("TR15", "c012"): "sc-1de9278f634d1c5c",
        ("TR16", "c005"): "sc-1de9278f634d1c5c", ("TR16", "c006"): "sc-1de9278f634d1c5c", ("TR16", "c011"): "sc-1de9278f634d1c5c", ("TR16", "c003"): "sc-1de9278f634d1c5c",
        ("VAL01", "c005"): "sc-b8b6ca73bc64df23", ("VAL01", "c004"): "sc-b8b6ca73bc64df23", ("VAL01", "c003"): "sc-b8b6ca73bc64df23", ("VAL01", "c008"): "sc-b8b6ca73bc64df23",
        ("VAL02", "c008"): "sc-b8b6ca73bc64df23", ("VAL02", "c003"): "sc-b8b6ca73bc64df23", ("VAL02", "c006"): "sc-b8b6ca73bc64df23", ("VAL02", "c002"): "sc-b8b6ca73bc64df23",
        ("VAL03", "c005"): "sc-63668197c74aa708", ("VAL03", "c008"): "sc-63668197c74aa708", ("VAL03", "c002"): "sc-63668197c74aa708", ("VAL03", "c006"): "sc-63668197c74aa708",
        ("VAL04", "c003"): "sc-63668197c74aa708", ("VAL04", "c008"): "sc-63668197c74aa708", ("VAL04", "c004"): "sc-63668197c74aa708", ("VAL04", "c002"): "sc-63668197c74aa708",
    }

    rows: list[dict] = []
    for qid, question, family_label, split_name, entries in QUESTION_SPECS:
        seen_chunks: set[str] = set()
        for suffix, label, hard_neg, reason in entries:
            doc_id = doc_for_family_suffix[(qid, suffix)]
            chunk_id = f"{doc_id}#{suffix}"
            assert chunk_id in chunks, chunk_id
            assert chunk_id not in seen_chunks, f"duplicate passage in {qid}: {chunk_id}"
            seen_chunks.add(chunk_id)
            c = chunks[chunk_id]
            split_row = splits[doc_id]
            assert split_row["split"] not in EXCLUDED_SPLITS, f"public eval doc leaked: {doc_id}"
            assert split_row["case_family_id"] not in EXCLUDED_FAMILIES, f"excluded family leaked: {doc_id}"
            assert c["text"] == docs[doc_id]["text"][c["offset_start"]:c["offset_end"]]
            w = re.findall(r"[a-z0-9]+", c["text"].lower())
            ngrams = set(tuple(w[i:i + 12]) for i in range(max(0, len(w) - 11)))
            assert not (ngrams & ref_ngrams), f"passage overlaps public reference text: {chunk_id}"
            rows.append({
                "row_id": f"R{len(rows) + 1:03d}",
                "question_id": qid,
                "question": question,
                "passage": c["text"],
                "passage_id": chunk_id,
                "chunk_id": chunk_id,
                "document_id": c["document_id"],
                "case_family_id": split_row["case_family_id"],
                "family_label": family_label,
                "document_title": c["title"],
                "offset_start": c["offset_start"],
                "offset_end": c["offset_end"],
                "text_sha256": c["text_sha256"],
                "label": label,
                "hard_negative": bool(hard_neg),
                "reason": reason,
                "split": split_name,
                "question_split": split_name,
                "corpus_split": split_row["split"],
                "check_method": "manual reading of exact source chunk in context by the coding agent",
                "checked": True,
            })

    # Fold the validation family labels to actual corpus family IDs
    for r in rows:
        if r["question_id"].startswith("VAL"):
            r["family_label"] = r["question_id"].split("VAL")[0] + "val-" + r["document_id"]

    # Validation constraints
    train = [r for r in rows if r["question_split"] == "train"]
    val = [r for r in rows if r["question_split"] == "validation"]
    tr_q = {r["question_id"] for r in train}
    val_q = {r["question_id"] for r in val}
    tr_fams = {r["case_family_id"] for r in train}
    val_fams = {r["case_family_id"] for r in val}
    assert len(rows) >= 60, len(rows)
    assert len(tr_q) >= 10 and len(tr_fams) >= 5, (len(tr_q), len(tr_fams))
    assert len(val_q) >= 3 and len(val_fams) >= 2, (len(val_q), len(val_fams))
    assert not (tr_fams & val_fams), "validation families must be held out completely"
    for qid in tr_q | val_q:
        q_rows = [r for r in rows if r["question_id"] == qid]
        assert any(r["label"] == 1 for r in q_rows) and any(r["label"] == 0 for r in q_rows), qid
        assert any(r["label"] == 0 and r["hard_negative"] for r in q_rows), f"no hard negative in {qid}"

    config.ensure_dirs()
    write_jsonl(config.CHECKED_PAIRS_PATH, rows)
    summary = {
        "rows": len(rows),
        "distinct_questions": len(tr_q | val_q),
        "train_rows": len(train),
        "train_questions": len(tr_q),
        "train_families": len(tr_fams),
        "validation_rows": len(val),
        "validation_questions": len(val_q),
        "validation_families": len(val_fams),
        "families": sorted(tr_fams | val_fams),
        "hard_negative_rows": sum(1 for r in rows if r["hard_negative"]),
        "label_counts": {"relevant": sum(1 for r in rows if r["label"] == 1),
                         "irrelevant": sum(1 for r in rows if r["label"] == 0)},
        "checking_method": "Each passage was read in its source document context and labelled 1 (answers/addresses the question) or 0 (different issue, narrative-only, or misleading word match). Labels and reasons are stored per row.",
        "exclusions": [
            "public_eval and shared_public_reference documents and all supplied reference passages are excluded from questions and passages",
            "family-a330c08ff684ecce is excluded because its train record shares 12-gram text with supplied reference passages",
            "validation families family-aftaruddin-under-raiyat and family-anup-roy-pay-upgradation are held out from training completely",
        ],
        "path": "annotations/checked_pairs.jsonl",
    }
    write_json(config.RERANKER_DIR / "pairs_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

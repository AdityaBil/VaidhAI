"""Create the manually checked Task 3 relevance pairs from train cases only.

Every row is one (question, passage, label). Passages are exact chunks from
artifacts/corpus/chunks.jsonl (document IDs and offsets preserved). Labels and
reasons were checked by reading the full source passages in context. Validation
families are held out completely before training.

Expanded from 80 rows / 20 questions / 10 families to 220 rows / 48 questions /
24 distinct case families (18 train families, 6 held-out validation families),
with both same-case hard negatives and cross-case negatives matching real
Hybrid top-20 pools.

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

# (question_id, question, family_label, split, [(doc_id, chunk_suffix, label, hard_negative, reason), ...])
QUESTION_SPECS = [
    # =========================================================================
    # ORIGINAL 8 TRAIN FAMILIES (TR01-TR16, 64 rows)
    # =========================================================================
    ("TR01", "When will a High Court interfere under Article 227 with an order passed in arbitration proceedings?",
     "family-deep-industries-ar227", "train", [
        ("sc-2a0201a6338e4e2f", "c016", 1, False, "Directly states the Article 227 standard: interference is restricted to orders patently lacking inherent jurisdiction."),
        ("sc-2a0201a6338e4e2f", "c010", 1, False, "States the Article 227 power may be exercised in cases of patent lack of jurisdiction."),
        ("sc-2a0201a6338e4e2f", "c012", 0, True, "Quotes Section 5 and Section 37 appealable orders; shares arbitration/court words but does not state the Article 227 standard."),
        ("sc-2a0201a6338e4e2f", "c003", 0, False, "Factual history of the claim petition, blacklisting and Section 16 application; not about the Article 227 standard."),
    ]),
    ("TR02", "What happens to a challenge under Section 16 of the Arbitration Act when the tribunal dismisses it before the final award?",
     "family-deep-industries-ar227", "train", [
        ("sc-2a0201a6338e4e2f", "c029", 1, False, "Holds that the challenge to dismissal of the Section 16 application must await the final award and may be raised under Section 34."),
        ("sc-2a0201a6338e4e2f", "c024", 1, False, "Explains that a party without a Section 37 appeal must wait until the award is passed and can use Section 34."),
        ("sc-2a0201a6338e4e2f", "c006", 0, True, "Discusses the Section 17 stay and Sections 5/37; same arbitration jurisdiction words but not the timing of a Section 16 challenge."),
        ("sc-2a0201a6338e4e2f", "c011", 0, False, "Sets out Section 5 and Section 37 text and the stay dispute; not about challenging a Section 16 order."),
    ]),
    ("TR03", "Can an executing court reopen an award decree on the ground that the arbitrator filed the award after the limitation period?",
     "family-bhawarlal-award-execution", "train", [
        ("sc-52db978f071281c1", "c011", 1, False, "Explains that whether the award was filed by the arbitrator or at the decree-holder's instance is a mixed question of law and fact and cannot make the decree a nullity."),
        ("sc-52db978f071281c1", "c005", 1, False, "Records the holding that the executing court had no jurisdiction to go behind the decree and that limitation was a mixed question of law and fact."),
        ("sc-52db978f071281c1", "c004", 0, True, "Narrates the Section 47 objection and filing dates; shares award/limitation words but does not decide whether the executing court can reopen the decree."),
        ("sc-52db978f071281c1", "c002", 0, False, "Procedural history of the remand order; not the rule on execution."),
    ]),
    ("TR04", "What step was available to a party served with notice of an award filed in court before the award was made a rule of the court?",
     "family-bhawarlal-award-execution", "train", [
        ("sc-52db978f071281c1", "c009", 1, False, "Shows that despite service of notice the party filed no objection under Section 30 before the award was made rule of the court."),
        ("sc-52db978f071281c1", "c002", 0, True, "About Section 47 objections raised later in execution; shares objections/award/decree words but concerns execution, not the filing stage."),
        ("sc-52db978f071281c1", "c006", 0, False, "Counsel's contention on limitation and jurisdiction in execution; not about challenging the award at the notice stage."),
        ("sc-52db978f071281c1", "c005", 0, False, "Execution-stage argument on going behind the decree; answers a different issue."),
    ]),
    ("TR05", "When is a sale of immovable property completed if the sale deed is required to be registered?",
     "family-ram-saran-registration-sale", "train", [
        ("sc-053834f2b5372087", "c013", 1, False, "States a sale required to be registered is not complete until registration is complete, and Section 47 does not change that."),
        ("sc-053834f2b5372087", "c002", 1, False, "Headnote holding that the sale was completed only when registration was complete; Section 47 only lets the deed operate from an earlier date."),
        ("sc-053834f2b5372087", "c022", 0, True, "Quotes Section 61(2) on registration being deemed complete; shares registration-completion words but addresses the registering officer's duty, not sale completion."),
        ("sc-053834f2b5372087", "c019", 0, False, "Discusses whether Transfer of Property Act or Mohammedan law governs sale; does not state when registration completes a sale."),
    ]),
    ("TR06", "Does Section 47 of the Registration Act make a registered sale deed effective from its execution date for deciding whether a pre-emption demand was timely?",
     "family-ram-saran-registration-sale", "train", [
        ("sc-053834f2b5372087", "c014", 1, False, "Rejects the argument that Section 47 makes the sale complete on the execution date and applies the registration-completion view."),
        ("sc-053834f2b5372087", "c013", 1, False, "Explains Section 47 only permits operation from an earlier date and does not make the sale complete earlier."),
        ("sc-053834f2b5372087", "c010", 0, True, "Summarises the High Court's registration-completion view and the appellant's Section 47 argument; shares s.47/pre-emption words but is party argument, not the holding."),
        ("sc-053834f2b5372087", "c008", 0, False, "Background on the pre-emption suit and demand requirements; not about the effect of Section 47."),
    ]),
    ("TR07", "How did the court assess whether the disputed wall and khaprail were more than 12 years old?",
     "family-hari-chand-adverse-possession", "train", [
        ("sc-42b9b347d56b24dd", "c023", 1, False, "Relies on the defendant's evidence and the Amin report to find the wall existed about 28 years and faulted the lower appellate court for ignoring it."),
        ("sc-42b9b347d56b24dd", "c024", 1, False, "Finds from the witnesses that the wall with khaprail existed about 28 years and was not a recent construction."),
        ("sc-42b9b347d56b24dd", "c003", 0, True, "Procedural summary saying the lower court found the respondent failed to prove 12 years; shares the exact phrase but does not give the evidence assessment."),
        ("sc-42b9b347d56b24dd", "c008", 0, False, "Pleaded facts about the sale deed and alleged encroachment; not about the age of the wall."),
    ]),
    ("TR08", "What was the plaintiff's pleaded case about how and when the defendant encroached on his land?",
     "family-hari-chand-adverse-possession", "train", [
        ("sc-42b9b347d56b24dd", "c009", 1, False, "Sets out the plaintiff's allegation that during his absence the defendant raised a low mud wall and khaprail in May 1961."),
        ("sc-42b9b347d56b24dd", "c008", 1, False, "Pleads the purchase, the compound wall and the defendant's alleged encroachment during the plaintiff's absence."),
        ("sc-42b9b347d56b24dd", "c022", 0, True, "Trial court's assessment of evidence that the wall was 25-30 years old; shares encroachment/wall words but is the defence-side finding, not the plaintiff's pleading."),
        ("sc-42b9b347d56b24dd", "c004", 0, False, "About the review application and partition deed; unrelated to the encroachment pleading."),
    ]),
    ("TR09", "What rule applies when the driver of the offending vehicle did not hold a valid driving licence?",
     "family-parminder-motor-compensation", "train", [
        ("sc-e821279055922c34", "c019", 1, False, "States the 'pay and recover' principle: the insurer pays the victim and recovers from the owner when the driver lacks a valid licence."),
        ("sc-e821279055922c34", "c006", 0, True, "Records that the MACT found invalid licences and absolved the insurer; shares the licence issue but does not state the pay-and-recover rule."),
        ("sc-e821279055922c34", "c004", 0, False, "The insurer's plea about invalid licences; only a pleading, not the legal rule."),
        ("sc-e821279055922c34", "c005", 0, False, "MACT's compensation arithmetic and notional income; unrelated to the licence rule."),
    ]),
    ("TR10", "How does permanent disability affect a claimant's future earning capacity when compensation is assessed?",
     "family-parminder-motor-compensation", "train", [
        ("sc-e821279055922c34", "c012", 1, False, "Sets out the three-step approach to whether permanent disability affects actual earning capacity."),
        ("sc-e821279055922c34", "c014", 1, False, "Explains limited awards for loss of future earning capacity where a claimant continues in service or is shifted to a lesser post."),
        ("sc-e821279055922c34", "c005", 0, True, "Case-specific arithmetic using a 75% functional disability and multiplier 18; shares disability/compensation words but not the legal approach."),
        ("sc-e821279055922c34", "c002", 0, False, "Background facts of the road accident; unrelated to the assessment method."),
    ]),
    ("TR11", "Can a bank's suit be dismissed because the plaint was signed by an officer without a formal letter of authority?",
     "family-united-bank-plaint-signing", "train", [
        ("sc-12cb93e0f0bcbd28", "c007", 1, False, "Holds that procedural defects in signing should not defeat a just cause and frames the question as whether the plaint was duly signed by a competent person."),
        ("sc-12cb93e0f0bcbd28", "c008", 1, False, "Explains Order 6 Rule 14 with Order 29 Rule 1: an officer can sign for a company and a formal letter of authority is not always needed."),
        ("sc-12cb93e0f0bcbd28", "c009", 1, False, "Holds that an officer may sign by virtue of office and the corporation can ratify the signing."),
        ("sc-12cb93e0f0bcbd28", "c005", 0, True, "Trial court findings on the loan amount and guarantors' liability; shares bank/suit/respondent words but addresses a different issue."),
    ]),
    ("TR12", "What did the trial court decide about the guarantors' liability in the bank's recovery suit?",
     "family-united-bank-plaint-signing", "train", [
        ("sc-12cb93e0f0bcbd28", "c003", 1, False, "Records the guarantor's plea that her guarantee was limited to Rs 50,000 and the issues framed on the loan and guarantee."),
        ("sc-12cb93e0f0bcbd28", "c005", 1, False, "States the trial court held respondent no.3 not liable and respondent no.2 liable for Rs 55,699.20 plus interest, and dismissed the suit on issue 1."),
        ("sc-12cb93e0f0bcbd28", "c007", 0, True, "Appeal posture on whether the plaint was duly signed; shares bank/suit/courts words but not guarantor liability."),
        ("sc-12cb93e0f0bcbd28", "c010", 0, False, "Law on ratification of the officer's signature; unrelated to guarantor liability."),
    ]),
    ("TR13", "Why does Rule 72 require the District Officer to notify an area that is available for regrant of a mining lease?",
     "family-aone-granites-mining-regrant", "train", [
        ("sc-dc50696b7d88392f", "c028", 1, False, "Explains the object of Rule 72 is transparency and preventing under-hand dealing by notifying the public."),
        ("sc-dc50696b7d88392f", "c030", 1, False, "Explains that not following Rule 72 can lead to favouritism, bias and corruption, which the rule is designed to prevent."),
        ("sc-dc50696b7d88392f", "c021", 0, True, "Sets out the amended Rule 72 notice and application periods; shares Rule 72 words but describes procedure, not why notification is required."),
        ("sc-dc50696b7d88392f", "c019", 0, False, "Describes royalty, dead rent and the insertion of Rule 72; unrelated to the purpose of notification."),
    ]),
    ("TR14", "Does Rule 72 apply where the area was earlier held under an auction/tender lease under Chapter IV and later brought under the normal grant procedure?",
     "family-aone-granites-mining-regrant", "train", [
        ("sc-dc50696b7d88392f", "c032", 1, False, "Rejects the argument that Rule 72 cannot apply because the area was earlier held under auction/tender under Chapter IV, noting the area was brought under Chapter II procedure."),
        ("sc-dc50696b7d88392f", "c013", 0, True, "Records a submission that Rule 72 applies to regrant irrespective of earlier Chapter II or IV grant; it is argument, not the court's holding."),
        ("sc-dc50696b7d88392f", "c020", 0, False, "Quotes Rule 72(1)-(2) notice procedure; not about Chapter IV applicability."),
        ("sc-dc50696b7d88392f", "c028", 0, False, "Explains the general transparency object of Rule 72; not the Chapter IV question."),
    ]),
    ("TR15", "Can the Excise Commissioner cancel a licence because the licensee failed to pay a penalty imposed under Section 80(2)?",
     "family-karnal-distillery-licence", "train", [
        ("sc-1de9278f634d1c5c", "c020", 1, False, "Holds the grounds for cancellation are in Section 36(a)-(g), default in paying a penalty is absent, and the Commissioner could not cancel for that default."),
        ("sc-1de9278f634d1c5c", "c021", 1, False, "Rejects the argument that Section 80 allows a fine in lieu of cancellation; holds the cancellation orders were not authorised by law."),
        ("sc-1de9278f634d1c5c", "c002", 0, True, "Narrates the penalty order, writ petition and notice; shares penalty/cancellation words but is factual history."),
        ("sc-1de9278f634d1c5c", "c012", 0, False, "History of the High Court order on recovery of penalty as arrears; not the cancellation power."),
    ]),
    ("TR16", "Why was a penalty imposed with a threat of licence cancellation held impermissible?",
     "family-karnal-distillery-licence", "train", [
        ("sc-1de9278f634d1c5c", "c005", 1, False, "Holds Section 80(2) does not authorise a conditional order and a penalty by threat of cancellation is not permissible."),
        ("sc-1de9278f634d1c5c", "c006", 1, False, "Rejects the contention that Section 80(2) permits a fine in lieu of cancellation effective in default."),
        ("sc-1de9278f634d1c5c", "c011", 0, True, "Quotes the Commissioner's order imposing the penalty; shares penalty/licence words but is the order under challenge, not the reasoning."),
        ("sc-1de9278f634d1c5c", "c003", 0, False, "Recounts the notice and the company's default; background facts only."),
    ]),

    # =========================================================================
    # 10 NEW TRAIN FAMILIES (TR17-TR36, 100 rows, 5 passages/question)
    # =========================================================================
    # F9: V.S. Palanichamy Chettiar Firm vs C. Alagappan (sc-1b274f17b9d58518)
    ("TR17", "Does the executing court retain power under Section 28 of the Specific Relief Act to extend time for depositing balance consideration?",
     "family-24c10e53ca5af7af", "train", [
        ("sc-1b274f17b9d58518", "c010", 1, False, "Quotes Sardar Mohan Singh holding that under Section 28(1) the trial court does not become functus officio and may enlarge time to pay."),
        ("sc-1b274f17b9d58518", "c019", 1, False, "Applies Ramankutty Guptan: when the trial court and executing court are the same, the executing court can entertain an extension application."),
        ("sc-1b274f17b9d58518", "c003", 0, True, "Describes the decree-holders' late deposit and executing court dismissal; shares deposit/executing court words without stating the Section 28 power rule."),
        ("sc-1b274f17b9d58518", "c001", 0, False, "Procedural opening summarizing the two appeals and original sale agreements."),
        ("sc-73f8e5040cbd8f39", "c002", 0, False, "Cross-case negative from bank overdraft dispute; unrelated to Section 28 specific performance."),
    ]),
    ("TR18", "Why did the Supreme Court refuse to grant extension of time after a five-year delay in depositing the decree amount?",
     "family-24c10e53ca5af7af", "train", [
        ("sc-1b274f17b9d58518", "c022", 1, False, "Explains no fault was attributed to the vendor and granting time after five years would exceed the limitation period for filing the suit itself."),
        ("sc-1b274f17b9d58518", "c023", 1, False, "Concludes no explanation came from decree-holders for non-payment, so equity demands refusing extension of time."),
        ("sc-1b274f17b9d58518", "c011", 0, True, "Cites K. Kalpana Saraswathi on extending time in equitable discretion; mentions extension of time but does not explain why extension was refused here."),
        ("sc-1b274f17b9d58518", "c005", 0, False, "Quotes Section 16(c) personal bars on readiness and willingness rather than the delay reasoning for Section 28 extension."),
        ("sc-80c1d776f0a6abcd", "c002", 0, False, "Cross-case negative about flyover cracks and expert reports; unrelated to decree deposit delay."),
    ]),
    # F10: C.K. Sasankan vs Dhanalakshmi Bank Ltd (sc-73f8e5040cbd8f39)
    ("TR19", "What statutory limits does Section 34 CPC place on further interest awarded in a money decree for a commercial transaction?",
     "family-516119d17d5c3806", "train", [
        ("sc-73f8e5040cbd8f39", "c006", 1, False, "Quotes the Section 34 proviso: commercial-transaction further interest may exceed 6% p.a. but cannot exceed the contractual or nationalised bank lending rate."),
        ("sc-73f8e5040cbd8f39", "c007", 1, False, "Quotes Section 34(2) and explains interest under Section 34 must be at a reasonable rate on the principal amount in the court's discretion."),
        ("sc-73f8e5040cbd8f39", "c004", 0, True, "Recounts appellant counsel's contention that 25% and 19.4% violate Section 34; party submission, not the statutory limit."),
        ("sc-73f8e5040cbd8f39", "c002", 0, False, "Factual narrative of the 1973 and 1980 overdraft facilities and DRT transfer."),
        ("sc-1b274f17b9d58518", "c003", 0, False, "Cross-case negative about specific performance balance deposits; unrelated to Section 34 interest."),
    ]),
    ("TR20", "What rate of pendente lite and future interest did the court finally consider reasonable instead of 25% compounded quarterly?",
     "family-516119d17d5c3806", "train", [
        ("sc-73f8e5040cbd8f39", "c010", 1, False, "Finds the awarded pendente lite and future interest exorbitant and directs payment at 9% as just, proper and reasonable."),
        ("sc-73f8e5040cbd8f39", "c009", 0, True, "Discusses Clariant International and motor-accident 9% interest cases as precedent background without stating the final order on the bank loan."),
        ("sc-73f8e5040cbd8f39", "c003", 0, True, "States the DRT's original 25% compounding quarterly and 19.4% simple interest award, which the court replaced."),
        ("sc-73f8e5040cbd8f39", "c001", 0, False, "Case caption and procedural opening of the civil appeal."),
        ("sc-f62189e6648a7486", "c006", 0, False, "Cross-case negative on Section 31(1) land acquisition tender; unrelated to bank decree interest."),
    ]),
    # F11: State of Kerala vs M/S Rds Project Limited (sc-80c1d776f0a6abcd)
    ("TR21", "Why did the Supreme Court set aside the High Court's order directing a load test on the Palarivattom flyover?",
     "family-f0caf9530048b9e0", "train", [
        ("sc-80c1d776f0a6abcd", "c012", 1, False, "Holds the High Court failed to apply judicial review parameters under Article 14 and substituted its view for an expert committee report."),
        ("sc-80c1d776f0a6abcd", "c013", 1, False, "Concludes accepting the expert committee report could not be called arbitrary and sets aside the High Court judgment."),
        ("sc-80c1d776f0a6abcd", "c010", 0, True, "Quotes the High Court's own reasoning favouring a load test before demolition; opposite of why the Supreme Court set it aside."),
        ("sc-80c1d776f0a6abcd", "c005", 0, True, "Summarises the technical committee's note on crack widths and cost comparison; shares load test words without stating the judicial review holding."),
        ("sc-51146cb6f2d4a901", "c004", 0, False, "Cross-case negative about Section 14 Limitation Act mortgage suit."),
    ]),
    ("TR22", "What divergent technical proposals did the State Government place before its five-member Expert Committee?",
     "family-f0caf9530048b9e0", "train", [
        ("sc-80c1d776f0a6abcd", "c002", 1, False, "Sets out the competing reports: IIT Madras recommended carbon-fibre repair while Dr. E. Sreedharan recommended demolition and PSC girder reconstruction."),
        ("sc-80c1d776f0a6abcd", "c005", 1, False, "Compares IIT Madras strengthening (Rs 7.31 crores, unstated service life) against Dr. Sreedharan's replacement (Rs 18.71 crores, 100-year life)."),
        ("sc-80c1d776f0a6abcd", "c011", 0, True, "Sets out the High Court's operative directions for conducting a load test within three months rather than the two competing proposals."),
        ("sc-80c1d776f0a6abcd", "c013", 0, False, "Final appellate disposition setting aside the High Court judgment."),
        ("sc-55e8b8c461ddc63e", "c007", 0, False, "Cross-case negative about Haryana solvent extraction plant land and licences."),
    ]),
    # F12: Mahabir Vegetable Oils Pvt. Ltd. vs State of Haryana (sc-55e8b8c461ddc63e)
    ("TR23", "When can a delegated legislative amendment to tax-exemption rules operate with retrospective effect?",
     "family-55dae5f33de0f96d", "train", [
        ("sc-55e8b8c461ddc63e", "c032", 1, False, "Holds subordinate legislation can operate retrospectively only if the parent Act authorises it, so retrospective effect applied only after Section 64(2A) took effect."),
        ("sc-55e8b8c461ddc63e", "c033", 1, False, "Concludes the 1996 and pre-2001 amendments could not retrospectively take away accrued rights."),
        ("sc-55e8b8c461ddc63e", "c014", 0, True, "Quotes the High Court/Committee view asserting no restraint on delegated legislation; rejected reasoning, not the Supreme Court's rule."),
        ("sc-55e8b8c461ddc63e", "c007", 0, False, "Chronology of land purchase, GST registration and erection contract."),
        ("sc-4e616e891a724755", "c003", 0, False, "Cross-case negative about CNT Act Section 71A restoration applications."),
    ]),
    ("TR24", "What foundation must a petitioner plead to invoke the doctrine of promissory estoppel against the government?",
     "family-55dae5f33de0f96d", "train", [
        ("sc-55e8b8c461ddc63e", "c029", 1, False, "Quotes Bannari Amman Sugars holding clear, sound and positive foundation must be laid showing reliance and alteration of position; bald expressions fail."),
        ("sc-55e8b8c461ddc63e", "c012", 0, True, "Discusses manifest arbitrariness standard for delegated legislation and negative-list revision, not the pleading standard for promissory estoppel."),
        ("sc-55e8b8c461ddc63e", "c032", 0, True, "Discusses retrospective delegated legislation under Section 64(2A), not the foundation for promissory estoppel."),
        ("sc-55e8b8c461ddc63e", "c007", 0, False, "Factual timeline of plant construction and power connection."),
        ("sc-3a198d7584b7545f", "c009", 0, False, "Cross-case negative quoting maritime disability compensation clauses."),
    ]),
    # F13: Arjan Singh vs Punit Ahluwalia (sc-4b46818ade686364)
    ("TR25", "What is the difference between the first part and the second part of Order 23 Rule 3 CPC on compromising a suit?",
     "family-702198830cce9d5d", "train", [
        ("sc-4b46818ade686364", "c015", 1, False, "Quotes Pushpa Devi Bhagat explaining the first part covers signed written agreements adjusted by mutual promises."),
        ("sc-4b46818ade686364", "c016", 1, False, "Explains the second part covers cases where the defendant satisfies the plaintiff so nothing remains to be executed."),
        ("sc-4b46818ade686364", "c005", 0, True, "States senior counsel's contention that the first part applied; argument only, not the legal distinction."),
        ("sc-4b46818ade686364", "c002", 0, False, "Background of the two competing specific-performance suits and impleadment orders."),
        ("sc-f28f8bd84b889bdf", "c009", 0, False, "Cross-case negative about UP Government premises eviction notices."),
    ]),
    ("TR26", "What is the legal effect of a sale deed executed after a time-limited interim injunction expired without extension while the suit was pending?",
     "family-702198830cce9d5d", "train", [
        ("sc-4b46818ade686364", "c019", 1, False, "Holds the expired injunction was not technically operative, yet the sale deed is hit by lis pendens under Section 52 TPA and does not bind the appellant."),
        ("sc-4b46818ade686364", "c024", 1, False, "Confirms no operative injunction existed and a court cannot pass a retrospective injunction under Section 94 CPC supplemental proceedings."),
        ("sc-4b46818ade686364", "c018", 0, True, "States the question and notes the High Court held transactions violating an injunction are void; does not give the Court's holding on the expired order."),
        ("sc-4b46818ade686364", "c006", 0, True, "Summarises respondent's argument confining breach remedies to Order 39 Rule 2A; party contention, not holding."),
        ("sc-f62189e6648a7486", "c001", 0, False, "Cross-case negative opening of DDA land acquisition appeal."),
    ]),
    # F14: DDA vs Rajender Singh (sc-f62189e6648a7486)
    ("TR27", "Under Section 24(2) of the 2013 Land Acquisition Act, when does a deemed lapse of acquisition occur?",
     "family-cdfcd2a2b1359087", "train", [
        ("sc-f62189e6648a7486", "c004", 1, False, "Quotes Indore Development Authority para 366.3: 'or' is read as 'nor'/'and', so lapse occurs only if neither possession is taken nor compensation paid."),
        ("sc-f62189e6648a7486", "c007", 1, False, "Quotes para 366.7-366.8: once possession is taken there is no lapse, and lapse requires five years' inaction before 1-1-2014."),
        ("sc-f62189e6648a7486", "c001", 0, True, "Narrates the High Court's declaration of deemed lapse under Section 24(2) that was overturned; shares Section 24(2) words without the rule."),
        ("sc-f62189e6648a7486", "c003", 0, True, "Quotes para 366.1-366.2 on Section 24(1)(a)/(b) award window rather than the twin conditions of Section 24(2)."),
        ("sc-4b46818ade686364", "c015", 0, False, "Cross-case negative about Order 23 Rule 3 compromise."),
    ]),
    ("TR28", "Can a landowner who refused tendered compensation under Section 31(1) claim that acquisition lapsed under Section 24(2)?",
     "family-cdfcd2a2b1359087", "train", [
        ("sc-f62189e6648a7486", "c006", 1, False, "Quotes para 366.5: obligation to pay is complete upon tendering under Section 31(1), so landowners refusing payment cannot claim lapse."),
        ("sc-f62189e6648a7486", "c009", 0, True, "Summarises that both conditions must be satisfied and sets aside the High Court order; does not specifically address refusal of tender under Section 31(1)."),
        ("sc-f62189e6648a7486", "c004", 0, True, "Explains 'paid' excludes deposit in court and twin lapse conditions, not refusal of tender under Section 31(1)."),
        ("sc-f62189e6648a7486", "c001", 0, False, "Case caption and summary of High Court writ petition."),
        ("sc-80c1d776f0a6abcd", "c010", 0, False, "Cross-case negative about flyover load test."),
    ]),
    # F15: Deena vs Bharat Singh (sc-51146cb6f2d4a901)
    ("TR29", "What does 'good faith' and 'other cause of a like nature' require to exclude time under Section 14 of the Limitation Act?",
     "family-e7d1d0aa129a7da1", "train", [
        ("sc-51146cb6f2d4a901", "c013", 1, False, "Defines 'good faith' in Section 14 as exercise of due care and attention qualifying prosecution in a court lacking jurisdiction."),
        ("sc-51146cb6f2d4a901", "c015", 1, False, "Holds 'other cause of a like nature' is construed ejusdem generis with defect of jurisdiction making it impossible to decide on merits."),
        ("sc-51146cb6f2d4a901", "c004", 0, True, "Recounts pleaded issues and party arguments on good faith and Section 14 without stating the statutory interpretation."),
        ("sc-51146cb6f2d4a901", "c006", 0, True, "Quotes the Additional District Judge and High Court summaries rather than the Supreme Court's Section 14 test."),
        ("sc-4e616e891a724755", "c015", 0, False, "Cross-case negative about reasonable time under CNT Act Section 71A."),
    ]),
    ("TR30", "Why were the plaintiffs denied exclusion of time under Section 14 after withdrawing their earlier suit?",
     "family-e7d1d0aa129a7da1", "train", [
        ("sc-51146cb6f2d4a901", "c016", 1, False, "Holds the earlier suit was decreed on merits and never found unentertainable; omitting a necessary party (Smt. Ghogri) was laches, not good faith."),
        ("sc-51146cb6f2d4a901", "c018", 1, False, "Confirms plaintiffs persisted despite the written-statement objection on non-joinder, so they were ineligible for Section 14 exclusion."),
        ("sc-51146cb6f2d4a901", "c006", 0, True, "Summarises lower court reliance on Rabindra Nath without the Supreme Court's application to the withdrawal in appeal."),
        ("sc-51146cb6f2d4a901", "c013", 0, True, "States the general definition of good faith under Section 14 rather than why these plaintiffs were denied exclusion."),
        ("sc-73f8e5040cbd8f39", "c006", 0, False, "Cross-case negative quoting Section 34 CPC interest proviso."),
    ]),
    # F16: Fulchand Munda vs State of Bihar (sc-4e616e891a724755)
    ("TR31", "Could a fresh restoration application under Section 71A of the CNT Act rely on a 1948 amendment after an earlier High Court decree upheld possession?",
     "family-a5543b1234206ae5", "train", [
        ("sc-4e616e891a724755", "c014", 1, False, "Holds the earlier High Court decree bars treating possession as unlawful under the 1948 amendment to Section 46; Section 71A cannot reopen it."),
        ("sc-4e616e891a724755", "c013", 1, False, "Applies constructive res judicata to bar re-raising invalidity under Section 46 as it stood in 1922 and explains Section 71A prerequisites."),
        ("sc-4e616e891a724755", "c008", 0, True, "Summarises opposing counsel contentions on res judicata and Section 71A; arguments only, not the holding."),
        ("sc-4e616e891a724755", "c003", 0, False, "Factual narrative of prior rejected SAR applications and the appellant's caste/land claims."),
        ("sc-f28f8bd84b889bdf", "c004", 0, False, "Cross-case negative about UP Government Premises Act recovery."),
    ]),
    ("TR32", "If no limitation period is prescribed under Section 71A of the CNT Act, within what time must the Deputy Commissioner exercise the restoration power?",
     "family-a5543b1234206ae5", "train", [
        ("sc-4e616e891a724755", "c015", 1, False, "Holds the power must be exercised within a reasonable period of time, and a gap exceeding 50 years is not reasonable."),
        ("sc-4e616e891a724755", "c003", 0, True, "States earlier SAR applications were dismissed as barred by limitation, without stating the reasonable-time doctrine."),
        ("sc-4e616e891a724755", "c013", 0, True, "Explains Section 46 and Section 71A substantive transfer restrictions rather than time limits."),
        ("sc-4e616e891a724755", "c008", 0, False, "Records arguments on res judicata."),
        ("sc-3a198d7584b7545f", "c017", 0, False, "Cross-case negative on Rights of Persons with Disabilities Act definitions."),
    ]),
    # F17: State of UP vs Anand Swarup (sc-f28f8bd84b889bdf)
    ("TR33", "Can the government use the summary recovery procedure under the 1952 U.P. Act for premises let or occupied before the Act commenced?",
     "family-7d68891e3ba6244c", "train", [
        ("sc-f28f8bd84b889bdf", "c004", 1, False, "Headnote holding Sections 4 and 6 apply to non-time-barred arrears even if letting occurred prior to commencement."),
        ("sc-f28f8bd84b889bdf", "c018", 1, False, "Holds no party has a vested right in suit procedure; Sections 4, 6 and 12 apply to prior letting or occupation of government premises."),
        ("sc-f28f8bd84b889bdf", "c009", 0, True, "Recounts the notices issued under Sections 3 and 12 claiming damages; factual narrative, not the statutory rule."),
        ("sc-f28f8bd84b889bdf", "c021", 0, True, "Decides the separate requisition validity question rather than pre-Act letting."),
        ("sc-55e8b8c461ddc63e", "c014", 0, False, "Cross-case negative on sales tax exemption scheme."),
    ]),
    ("TR34", "Why did the State fail to prove the disputed house was requisitioned 'Government premises' under the 1952 Act?",
     "family-7d68891e3ba6244c", "train", [
        ("sc-f28f8bd84b889bdf", "c021", 1, False, "Finds no notification under Rule 75A was produced and no delegation under Section 2(5) empowered the District Magistrate, so premises were not proved requisitioned."),
        ("sc-f28f8bd84b889bdf", "c006", 1, False, "Headnote (ii) confirming no valid requisition order under Rule 81(2)(bb) and no delegation under Section 2(5) for Rule 75A."),
        ("sc-f28f8bd84b889bdf", "c018", 0, True, "Explains procedural recovery under Sections 4, 6 and 12 assuming premises are government premises."),
        ("sc-f28f8bd84b889bdf", "c022", 0, True, "Addresses whether the respondent could raise the point under Order 41 Rule 22 CPC rather than why requisition failed."),
        ("sc-1b274f17b9d58518", "c022", 0, False, "Cross-case negative about five-year delay in specific performance."),
    ]),
    # F18: Nawal Kishore Sharma vs Union of India (sc-3a198d7584b7545f)
    ("TR35", "Why was the seaman's dilated cardiomyopathy held not covered under Clause 21 disability compensation?",
     "family-de380d5fffdebb98", "train", [
        ("sc-3a198d7584b7545f", "c011", 1, False, "Holds Clause 5.9.F(ii) requires medical unfitness resulting from accidental injury while in employment; 'injury' cannot be stretched beyond contract intent."),
        ("sc-3a198d7584b7545f", "c012", 1, False, "Finds no injury was claimed and the heart condition could not reasonably be causally linked to the nine-month voyage."),
        ("sc-3a198d7584b7545f", "c003", 0, True, "Summarises appellant senior counsel's argument that dilated cardiomyopathy should count as internal injury; rejected argument."),
        ("sc-3a198d7584b7545f", "c009", 0, True, "Quotes the bare text of Clauses 21 and 25 without explaining why cardiomyopathy failed coverage."),
        ("sc-51146cb6f2d4a901", "c015", 0, False, "Cross-case negative about defect of jurisdiction under Section 14."),
    ]),
    ("TR36", "Does dilated cardiomyopathy qualify as a disability entitling a seaman to protection under the 1995 or 2016 Disability Acts?",
     "family-de380d5fffdebb98", "train", [
        ("sc-3a198d7584b7545f", "c017", 1, False, "Analyses Section 2(s) and 2(zc) of the 2016 Act and holds heart ailment / dilated cardiomyopathy is not a specified disability."),
        ("sc-3a198d7584b7545f", "c018", 1, False, "Concludes dilated cardiomyopathy falls outside both the 1995 and 2016 Acts, barring Section 47 benefits."),
        ("sc-3a198d7584b7545f", "c005", 0, True, "Records SCI counsel's submission about the Disability Act and Clause 25; party contention, not holding."),
        ("sc-3a198d7584b7545f", "c011", 0, True, "Discusses Clause 21 contractual injury requirement rather than the statutory Disability Acts."),
        ("sc-4b46818ade686364", "c019", 0, False, "Cross-case negative about lis pendens under Section 52 TPA."),
    ]),

    # =========================================================================
    # ORIGINAL 2 HELD-OUT VALIDATION FAMILIES (VAL01-VAL04, 16 rows)
    # =========================================================================
    ("VAL01", "Can an under-raiyat transfer his land rights under Section 108 of the Tripura Land Revenue and Land Reforms Act?",
     "family-aftaruddin-under-raiyat", "validation", [
        ("sc-b8b6ca73bc64df23", "c005", 1, False, "Reads Section 108 as prohibiting an under-raiyat from transferring his interest and explaining the protective purpose."),
        ("sc-b8b6ca73bc64df23", "c004", 1, False, "Defines under-raiyat and quotes Section 108(1) stating the interest is heritable but not transferable."),
        ("sc-b8b6ca73bc64df23", "c003", 0, True, "Recounts the parties' contentions including the Section 108 bar; shares the exact provision but is pleading/procedural history, not the rule."),
        ("sc-b8b6ca73bc64df23", "c008", 0, False, "Concerns the second appeal's jurisdiction and fraud by other parties; not the transfer bar."),
    ]),
    ("VAL02", "Was the High Court correct to set aside the concurrent finding of fact in the second appeal?",
     "family-aftaruddin-under-raiyat", "validation", [
        ("sc-b8b6ca73bc64df23", "c008", 1, False, "Holds the High Court exceeded its jurisdiction in setting aside a concurrent finding without a substantial question of law."),
        ("sc-b8b6ca73bc64df23", "c003", 1, False, "Shows the High Court set aside the concurrent finding as perverse; relevant to the second-appeal issue."),
        ("sc-b8b6ca73bc64df23", "c006", 0, True, "Holds that describing the seller as a raiyat cannot validate the sale; shares sale deed/raiyat words but a different issue."),
        ("sc-b8b6ca73bc64df23", "c002", 0, False, "Chain of sale deeds and revenue record background; unrelated to the second-appeal power."),
    ]),
    ("VAL03", "Who was entitled to the upgraded pay scales under the Memorandum dated 25 February 1999?",
     "family-anup-roy-pay-upgradation", "validation", [
        ("sc-63668197c74aa708", "c005", 1, False, "Quotes Clause 2(i): upgraded scales apply to Government employees currently in service of Prasar Bharati, not all past employees."),
        ("sc-63668197c74aa708", "c008", 1, False, "Holds the respondent was not entitled because the words require those working in or currently in service of Prasar Bharati."),
        ("sc-63668197c74aa708", "c002", 0, True, "Recounts the voluntary retirement date, CAT application and the appellant's stand; shares memorandum/benefits words but is factual history."),
        ("sc-63668197c74aa708", "c006", 0, False, "Deals with recovery of benefits, undertakings and effective dates; related to the memo but not who is eligible."),
    ]),
    ("VAL04", "What error did the Guwahati Bench of the Central Administrative Tribunal make after noting earlier Tribunal decisions?",
     "family-anup-roy-pay-upgradation", "validation", [
        ("sc-63668197c74aa708", "c003", 1, False, "States the Tribunal noted the earlier Principal Bench decision was binding and then abruptly held the applicant entitled."),
        ("sc-63668197c74aa708", "c008", 1, False, "Criticises the Tribunal for calling the coordinate bench view binding yet giving no reason why the respondent was entitled despite it."),
        ("sc-63668197c74aa708", "c004", 0, True, "Records the parties' arguments about existing incumbents and voluntary retirement; shares memorandum/benefits words but is not the Tribunal's error."),
        ("sc-63668197c74aa708", "c002", 0, False, "Background facts about Prasar Bharati and the CAT application."),
    ]),

    # =========================================================================
    # 4 NEW HELD-OUT VALIDATION FAMILIES (VAL05-VAL12, 40 rows, 5 passages/q)
    # =========================================================================
    # F19: Amar Krishna Ghose vs LIC (sc-04aa1bcb8d622040)
    ("VAL05", "Which forum had exclusive jurisdiction over the claim for arrears of salary from November and December 1955?",
     "family-944b723c7f066c92", "validation", [
        ("sc-04aa1bcb8d622040", "c020", 1, False, "Holds Rule 12A vests exclusive jurisdiction in the Tribunal for liabilities pertaining to controlled business, barring civil courts under Section 41."),
        ("sc-04aa1bcb8d622040", "c021", 1, False, "Confirms arrears of salary for Nov-Dec 1955 related to controlled business, so jurisdiction lay with the Tribunal, not the High Court."),
        ("sc-04aa1bcb8d622040", "c018", 0, True, "Recounts appellant's argument that civil courts had jurisdiction once assets vested; rejected contention."),
        ("sc-04aa1bcb8d622040", "c011", 0, False, "Lists all six reliefs claimed in the 1959 suit without deciding which forum had jurisdiction."),
        ("sc-2844eb1ef658b157", "c003", 0, False, "Cross-case negative about suspension and enquiry charges."),
    ]),
    ("VAL06", "Could the Life Insurance Tribunal decide whether the appellant's service stood terminated under Clause 3(2) of the 1956 Ordinance?",
     "family-944b723c7f066c92", "validation", [
        ("sc-04aa1bcb8d622040", "c023", 1, False, "Holds Rule 12A's wide wording gives the Tribunal exclusive jurisdiction to decide whether service terminated under Clause 3(2) of the Ordinance."),
        ("sc-04aa1bcb8d622040", "c003", 1, False, "Headnote (2) confirming the Tribunal alone had jurisdiction to decide termination under Clause 3(2) as a liability of controlled business."),
        ("sc-04aa1bcb8d622040", "c004", 0, True, "Addresses splitting the remaining claim between High Court and Central Government under Section 11(3), not the Tribunal's Clause 3(2) power."),
        ("sc-04aa1bcb8d622040", "c011", 0, False, "Lists the plaint reliefs without addressing Ordinance Clause 3(2) jurisdiction."),
        ("sc-5b4ae2bc6f0275a1", "c005", 0, False, "Cross-case negative on Section 80 CPC notice."),
    ]),
    # F20: U.P. State Textile Corporation Ltd vs P.C. Chaturvedi (sc-2844eb1ef658b157)
    ("VAL07", "Does non-payment of subsistence allowance automatically vitiate a departmental disciplinary enquiry?",
     "family-04bc7115a5805daf", "validation", [
        ("sc-2844eb1ef658b157", "c010", 1, False, "Holds prejudice must be specifically pleaded and established; mere non-payment of subsistence allowance does not ipso facto vitiate proceedings."),
        ("sc-2844eb1ef658b157", "c011", 1, False, "Notes the employee first requested subsistence allowance after the enquiry ended and cites Rule 41 eligibility conditions."),
        ("sc-2844eb1ef658b157", "c006", 0, True, "Summarises the High Court's overturned holding that non-payment violated Article 21 and vitiated the enquiry."),
        ("sc-2844eb1ef658b157", "c003", 0, False, "Factual chronology of complaints, suspension and six charges."),
        ("sc-ad43fdf0069f307f", "c005", 0, False, "Cross-case negative listing Banking Ombudsman issues."),
    ]),
    ("VAL08", "What proper relief should a court grant when setting aside punishment solely for non-supply of the enquiry report?",
     "family-04bc7115a5805daf", "validation", [
        ("sc-2844eb1ef658b157", "c016", 1, False, "Quotes B. Karunakar: set aside only if prejudice is shown, and direct reinstatement with liberty to continue the enquiry from furnishing the report."),
        ("sc-2844eb1ef658b157", "c017", 1, False, "States back wages and benefits must be left to the authority after culmination of the fresh enquiry, not automatically ordered."),
        ("sc-2844eb1ef658b157", "c014", 0, True, "Critiques the High Court on not signing the attendance register and notes it ordered full salary, without stating the B. Karunakar rule."),
        ("sc-2844eb1ef658b157", "c006", 0, True, "Records the High Court's overturned direction awarding full salary and allowances."),
        ("sc-04aa1bcb8d622040", "c020", 0, False, "Cross-case negative about Life Insurance Tribunal jurisdiction."),
    ]),
    # F21: Municipal Council Raghogarh vs National Fertilizer Ltd (sc-5b4ae2bc6f0275a1)
    ("VAL09", "Why were the Public Sector Undertakings not liable to pay external development charges demanded by the Municipal Council?",
     "family-11edc6cbca692465", "validation", [
        ("sc-5b4ae2bc6f0275a1", "c011", 1, False, "Holds the 1978 and 1983 Government Orders apply only to housing societies, colonizers and individuals, not PSUs building employee quarters not for sale/rent."),
        ("sc-5b4ae2bc6f0275a1", "c012", 1, False, "Confirms the PSUs are Government entities and affirms they are not liable for the external development fee."),
        ("sc-5b4ae2bc6f0275a1", "c007", 0, True, "Records the Municipal Council's argument and maintenance expenses justifying the Rs. 5/sq.m. demand; opposing contention."),
        ("sc-5b4ae2bc6f0275a1", "c005", 0, False, "Earlier round deciding Section 80 CPC and Section 319 notice maintainability, not fee liability."),
        ("sc-ad43fdf0069f307f", "c020", 0, False, "Cross-case negative on Banking Ombudsman duties."),
    ]),
    ("VAL10", "Why did the Supreme Court earlier reject the High Court's dismissal of the suits for want of statutory notice?",
     "family-11edc6cbca692465", "validation", [
        ("sc-5b4ae2bc6f0275a1", "c005", 1, False, "Notes the State of M.P. did not appeal (defeating Section 80 CPC bar) and the Council never pleaded Section 319 notice in its written statement."),
        ("sc-5b4ae2bc6f0275a1", "c003", 0, True, "States the Council raised Section 80 and Section 319 objections in first appeal without giving why the Supreme Court rejected them."),
        ("sc-5b4ae2bc6f0275a1", "c009", 0, False, "Describes PSU arguments about maintaining internal roads and electricity."),
        ("sc-5b4ae2bc6f0275a1", "c011", 0, True, "Addresses merits liability under Government Orders rather than statutory notice maintainability."),
        ("sc-2844eb1ef658b157", "c010", 0, False, "Cross-case negative on subsistence allowance prejudice."),
    ]),
    # F22: Canara Bank vs P.R.N. Upadhyaya (sc-ad43fdf0069f307f)
    ("VAL11", "Why did the Supreme Court confine the earlier Harbans Singh judgment to its own facts regarding bank loans to landlords?",
     "family-0b08b41fd5416ac2", "validation", [
        ("sc-ad43fdf0069f307f", "c016", 1, False, "Shows the Harbans Singh Bench was handicapped because RBI circulars under Sections 21 and 35 were not placed before it."),
        ("sc-ad43fdf0069f307f", "c019", 1, False, "Holds Harbans Singh is confined to its facts and is not law on statutory RBI circulars concerning term loans or quarterly rests."),
        ("sc-ad43fdf0069f307f", "c008", 0, True, "Quotes the Ombudsman's reliance on Harbans Singh to forbid quarterly rests; overturned view."),
        ("sc-ad43fdf0069f307f", "c005", 0, False, "Summarises the five issues framed by the Ombudsman without analysing Harbans Singh's record gap."),
        ("sc-5b4ae2bc6f0275a1", "c012", 0, False, "Cross-case negative about PSU external development fee."),
    ]),
    ("VAL12", "Why is a Banking Ombudsman required to follow RBI circulars when deciding a borrower's complaint about interest rates?",
     "family-0b08b41fd5416ac2", "validation", [
        ("sc-ad43fdf0069f307f", "c020", 1, False, "Holds an Ombudsman appointed under Section 35A of the Banking Regulation Act is obliged to comply with RBI circulars under Sections 21 and 35."),
        ("sc-ad43fdf0069f307f", "c021", 1, False, "Sets aside the award ignoring RBI circulars and remands the complaint for fresh disposal considering them."),
        ("sc-ad43fdf0069f307f", "c015", 0, True, "Critiques the Ombudsman's view of 'term loan' definition rather than his statutory duty under Section 35A to apply RBI circulars."),
        ("sc-ad43fdf0069f307f", "c008", 0, True, "Quotes the Ombudsman's award banning quarterly compounding, which ignored RBI circulars."),
        ("sc-04aa1bcb8d622040", "c023", 0, False, "Cross-case negative about Clause 3(2) termination under the LIC Ordinance."),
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

    # Determine each question's primary case family from its first (positive) passage
    rows: list[dict] = []
    for qid, question, family_label, split_name, entries in QUESTION_SPECS:
        primary_doc = entries[0][0]
        primary_family = splits[primary_doc]["case_family_id"]
        seen_chunks: set[str] = set()
        for doc_id, suffix, label, hard_neg, reason in entries:
            chunk_id = f"{doc_id}#{suffix}"
            assert chunk_id in chunks, chunk_id
            assert chunk_id not in seen_chunks, f"duplicate passage in {qid}: {chunk_id}"
            seen_chunks.add(chunk_id)
            c = chunks[chunk_id]
            split_row = splits[doc_id]
            assert split_row["split"] not in EXCLUDED_SPLITS, f"public eval doc leaked: {doc_id}"
            assert doc_id not in ref_doc_ids, f"public ref doc leaked: {doc_id}"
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
                "case_family_id": primary_family,
                "passage_case_family_id": split_row["case_family_id"],
                "family_label": family_label,
                "document_title": c["title"],
                "offset_start": c["offset_start"],
                "offset_end": c["offset_end"],
                "text_sha256": c["text_sha256"],
                "label": label,
                "hard_negative": bool(hard_neg),
                "is_cross_doc_negative": doc_id != primary_doc,
                "reason": reason,
                "split": split_name,
                "question_split": split_name,
                "corpus_split": split_row["split"],
                "check_method": "manual reading of full source chunk in context by the coding agent",
                "checked": True,
            })

    # Strict validation constraints: BOTH question primary families AND every passage's family
    # must stay completely disjoint between train and validation!
    train = [r for r in rows if r["question_split"] == "train"]
    val = [r for r in rows if r["question_split"] == "validation"]
    tr_q = {r["question_id"] for r in train}
    val_q = {r["question_id"] for r in val}
    tr_fams = {r["case_family_id"] for r in train}
    val_fams = {r["case_family_id"] for r in val}
    tr_p_fams = {r["passage_case_family_id"] for r in train}
    val_p_fams = {r["passage_case_family_id"] for r in val}
    assert len(rows) >= 60, len(rows)
    assert len(tr_q) >= 10 and len(tr_fams) >= 5, (len(tr_q), len(tr_fams))
    assert len(val_q) >= 3 and len(val_fams) >= 2, (len(val_q), len(val_fams))
    assert not (tr_fams & val_fams), f"validation families leaked into train: {tr_fams & val_fams}"
    assert not (tr_p_fams & val_p_fams), f"validation passage families leaked into train: {tr_p_fams & val_p_fams}"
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
        "cross_doc_negative_rows": sum(1 for r in rows if r["is_cross_doc_negative"]),
        "label_counts": {"relevant": sum(1 for r in rows if r["label"] == 1),
                         "irrelevant": sum(1 for r in rows if r["label"] == 0)},
        "checking_method": "Each full passage was read in its source document context and labelled 1 (answers/addresses the question) or 0 (different issue, narrative-only, party contention, or misleading word match). Labels and reasons are stored per row. Cross-doc negatives from other same-split families simulate real Hybrid pools.",
        "exclusions": [
            "public_eval and shared_public_reference documents and all supplied reference passages are excluded from questions and passages",
            "family-a330c08ff684ecce is excluded because its train record shares 12-gram text with supplied reference passages",
            f"6 validation families ({', '.join(sorted(val_fams))}) and all of their passages are held out from training completely",
        ],
        "path": "annotations/checked_pairs.jsonl",
    }
    write_json(config.RERANKER_DIR / "pairs_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

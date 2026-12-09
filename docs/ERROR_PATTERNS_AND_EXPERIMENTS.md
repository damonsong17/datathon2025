# Error patterns, experiments and candidate selection

Post-competition extension, December 2026. All numbers come from this implementation on the
grouped split in `artifacts/split_manifest.json` (train 6,001 / dev 2,000 / test 1,999). Train was
used for fitting and for discovering patterns, dev for choosing between designs, and test only once,
after the freeze. Each experiment is a saved script under `analysis/`; aggregate outputs are in
`results/`. Examples in this file are described, not quoted, because the client records stay local.

## 1. Where the baselines fail

Both offline baselines reject **no** Accepts on train or dev. Every baseline error is a missed Reject:

| Baseline (dev) | Missed Rejects | Reject recall |
|---|---|---|
| Team stages 1–2 (`original`) | 482 of 998 | 51.7% |
| Reference 17-rule subset (`reference`) | 197 of 998 | 80.3% |

Reading train Rejects that pass every baseline rule (`analysis/sample_uncaught.py`) showed that most
disagree with the **client description**, not with the structured documents: a widowed profile
described as "currently single", a different university or graduation year, an employer or job
title that does not match, a blank slot in a templated sentence ("from his grandmother, a respected ,
in ,"), an investment-attitude sentence that contradicts the risk or experience field, or an amount
in another currency.

## 2. Failure modes the new checks cover (train, clients carrying each item)

Counts are clients with at least one item of that family; a client can carry several. Every family
below occurs in **0** train Accepts except the expired passport, which occurs in both labels and
therefore never rejects.

| Family | Rejects | Accepts | Kind |
|---|---|---|---|
| MRZ component differs from passport field | 748 | 0 | structured contradiction |
| Narrative secondary-school year differs | 512 | 0 | narrative contradiction |
| Narrative degree year differs | 471 | 0 | narrative contradiction |
| Profile chronology broken (e.g. job before birth) | 426 | 0 | internal contradiction |
| Phone differs between account form and profile | 377 | 0 | structured contradiction |
| Name differs (account form, profile, passport) | 354 | 0 | structured contradiction |
| Mandatory profile field empty | 337 | 0 | absent |
| Narrative marital status differs | 280 | 0 | narrative contradiction |
| Blank inheritance slot in the narrative (profession, year, relationship) | 150–163 each | 0 | absent |
| Narrative job missing, extra, or with another start year | 1–138 | 0 | narrative |
| Investment-attitude statement contradicts risk / experience | 57 / 51 | 0 | narrative contradiction |
| Zero salary / savings above the bound / unusual passport validity | 49 / 47 / 40 | 0 | plausibility |
| Expired passport on 2025-04-01 | 118 | 96 | review only |

Full table: `results/evidence_stats_train.json`.

## 3. Both directions of the inconsistency hypothesis

| Split | Accepts with any discrepancy | Rejects with no discrepancy |
|---|---|---|
| train | 96 of 3,005 (all expired passports) | 181 of 2,996 |
| dev | 37 of 1,002 (all expired passports) | 42 of 998 |

So a contradiction almost always means Reject in this data, but about 5% of Rejects carry nothing
that any check, value range, category pair or contact cue separates from an Accept
(`analysis/unflagged_rejects.py`, `candidate_defects.py`, `plausibility.py`,
`categorical_combos.py`, `residual_cues.py`). Before the plausibility checks were added, 210 train
Rejects carried no item, and the reference rules caught only one of them. These cases are accepted
by every design tested here.

## 4. Experiments

| Id | Script | Question | Result | What it changed |
|---|---|---|---|---|
| E0 | `inventory.py` | Which fields identify the same case? | No passport number, name+birth date, MRZ or document repeats; 109 names and 158 e-mails recur | Grouping keys and assumptions |
| E1 | `grouping_check.py` | Are the large groups real? | Four groups of 13–19 clients came from generator tags (`remove`, `add`, `replace`, `swap`) inside list-valued passport numbers | Passport key restricted to passport-like values; tags excluded from all model inputs |
| — | `python -m onboarding parity` | Do the ports match the audit? | Stage 1 equals the team's `validation_results.csv` on all 10,000 clients; 2,565 and 4,005 Rejects caught, 0 Accepts rejected | Baselines accepted as faithful |
| E2 | `sample_uncaught.py` | Why do Rejects pass the rules? | Description-versus-profile discrepancies | Narrative extractor |
| E3 | `templates.py` | How varied is the narrative? | 16–280 delexicalised templates per section; top 50 cover 90–100% | Template-based, span-grounded extraction |
| E4 | `attitude_sentences.py` | Are attitude sentences a marker or a contradiction? | All 109 contradict risk or experience | Polarity check against the profile scale |
| E5 | `phrase_examples.py` | Exact template openers | Confirmed wording | Templates |
| E6 | `parse_coverage.py` | Coverage | 99.03% of characters, then 100% after fixing "St." abbreviations, a missing space after full stops, and a pronoun variant | — |
| E7 | `conventions.py` | Narrative conventions | Ages on 2025-04-01 (3,890/3,890 Accepts); "comes from" = domicile; career length = 2025 − first job; "after N years" = previous job end − first job start | Typed comparison rules |
| E8 | `evidence_stats.py` | Which checks misfire on Accepts? | Expired passport (96), property locations (39), job end years (32), employer names with commas (2) | Expiry made non-decisive; locations compared as sets; "since" no longer read as "ongoing"; profile-guided slot verification |
| E9–E12 | `unflagged_rejects.py`, `candidate_defects.py`, `plausibility.py`, `categorical_combos.py` | What do unflagged Rejects share? | Zero salaries (19), savings ratio (10), passport validity length (7); postal codes, phone shapes, 2025 years, "inherited a beautiful property", category pairs: no signal | Plausibility checks |
| E13 | `dev_errors.py` | Dev errors | One dev Reject only the reference caught (school diploma at age 8); three dev attitude sentences in wordings absent from train | Minimum-age checks (14 school, 15 first job, 17 degree); attitude cue lexicon for sentences outside the templates |
| E14 | `residual_cues.py` | Last cues | Meeting city, e-mail domain, phone prefix, preferred markets, summary wording: no signal | Search stopped |

Designs tried and dropped: rejecting on every contradiction including the expired passport (dev
96.05%, 37 false rejections); comparing property locations as multisets (39 false contradictions on
train Accepts); reading "has been … since" as an ongoing job (32 false contradictions); postal-code,
phone-shape and reference-year cues (present in Accepts as often as in Rejects).

## 5. Ablations on dev and why the candidate was selected

| Variant (fitted on train) | Dev accuracy | Change vs candidate | Discordant pairs (only candidate correct / only variant correct) |
|---|---|---|---|
| **candidate** | **97.75%** | — | — |
| structured checks only | 91.30% | −6.45 pp | 129 / 0 |
| narrative checks only | 81.00% | −16.75 pp | 335 / 0 |
| without plausibility checks | 97.35% | −0.40 pp | 8 / 0 (p = 0.008) |
| without learned lookups | 97.65% | −0.10 pp | 2 / 0 (p = 0.5) |
| reject on every contradiction (no training filter) | 96.05% | −1.70 pp | 37 / 3 |
| absent evidence never rejects | 94.15% | −3.60 pp | 72 / 0 |
| review cases mapped to Reject | 96.05% | −1.70 pp | 37 / 3 |
| reference rules first, then narrative checks | 96.75% | −1.00 pp | 20 / 0 |

The candidate had the highest dev accuracy, rejected no dev Accept, and every reject points to a
named comparison. The structured and narrative halves each fail on their own, so both stay. The
learned lookups change two dev decisions; they were kept because they are small, explainable tables
(domicile → currency, passport country → code and nationality) that replace the reference rules'
missing lookup files, and they add seven correct decisions on train. The review mapping (review →
Accept) was fixed before scoring the challenge format: a reject needs a decisive item, and review
cases on train are mostly Accepts with expired passports.

## 6. Held-out test (run once, after the freeze)

`artifacts/freeze.json` records the candidate's source hash; `benchmark --final` refuses to score
the test split if the package changed. Test accuracy: candidate 97.80% (954 TP, 0 FP, 1,001 TN,
44 FN), reference subset 91.00% (180 FN), team stages 1–2 76.34% (473 FN), majority 50.08%. All
44 missed Rejects carry no evidence of any kind; the 25 review cases are Accepts with expired
passports, mapped to Accept. Dev accuracy under the frozen code reproduced the selection run
exactly (97.75%).

## 7. Matched false-rejection rate

All baselines and the candidate have a 0% Accept false-rejection rate on dev, so recall is already
compared at a matched false-rejection rate: 95.5% (candidate) against 80.3% (reference) and 51.7%
(team stages 1–2). No score threshold drives the gain; the one learned cut-off (Reject share ≥ 0.99
per check family) gives the same families for any value between 0.56 and 1.0 on train.

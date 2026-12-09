# Julius Baer client onboarding: post-competition extension

Team DesparatelyDeepSeek's submission to the Julius Baer challenge (ETH ACE Datathon 2025), extended
after the competition with a reproducible offline benchmark and an evidence-based classifier. Every
rejection points to the fields or description spans that caused it. All numbers below were measured
on this implementation, on a held-out part of the 10,000 labelled challenge records, after the
competition. They are not competition scores.

**Result on the held-out test split (1,999 clients):** the evidence classifier reaches **97.80%**
accuracy with no false rejections. That is **+6.80 points** over an independent reimplementation of
the challenge winner's runnable rules (91.00%) and **+21.46 points** over the team's original
structured and MRZ stages (76.34%).

## Reproduce

Requirements: Python 3.9 or later, standard library only. No model checkpoint, API key or network
connection is needed. Git is needed only when the four `datathon_part*.zip` archives are not present
in the working tree.

```
python -m onboarding benchmark --final
```

This one command does the following:

- reads the four nested archives and checks their hashes against the reference copies;
- verifies the split manifest;
- checks that the candidate's code still matches `artifacts/freeze.json`;
- reruns the baseline parity checks;
- scores every method on train, dev and test, and writes one validated prediction file per method and split;
- writes `results/benchmark_final.md` and `.json`.

It takes about five minutes on a laptop CPU.

| Command | Purpose |
|---|---|
| `python -m onboarding split` | build or verify the train/dev/test manifest |
| `python -m onboarding parity` | whole-archive parity checks of the two ported baselines |
| `python -m onboarding benchmark` | score methods on train and dev (`--methods`, `--splits`) |
| `python -m onboarding explain --client client_123` | evidence behind one decision (`--redact` masks identifiers) |
| `python -m onboarding explain --input examples/synthetic_clients` | the same for fabricated example clients |
| `python -m onboarding predict --input <zip or folder> --out <file>` | label unlabelled clients in the challenge format |
| `python -m onboarding freeze` | record the candidate's source hash before a test run |
| `python -m unittest discover -s tests` | offline unit tests |

## Data, labels and split

- **Archives.** Each `datathon_partN.zip` holds 2,500 inner `client_N.zip` files with five JSON
  documents. The loader reads them from the repository root, or else from git `HEAD`. It checks
  each archive's git blob id and SHA-256 against the reference copies.
- **Label separation.** Labels go into a separate mapping. Methods receive only the four input
  documents: no client id, no label, no archive metadata.
- **ID validation.** Client ids must be unique across archives, follow `client_N`, and have all
  documents present. There are 10,000 clients: 5,008 Accept and 4,992 Reject.
- **Split.** 60/20/20 with seed 20261209, stratified by label at group level: train 6,001, dev 2,000,
  test 1,999.
- **Grouping.** Groups are connected components of shared identity keys: passport number from any
  document, name plus birth date, e-mail, phone, MRZ, and a digest of the documents. No passport
  number, name plus birth date, MRZ or document repeats across clients. The only shared keys are
  160 e-mail addresses, which look like coincidental name-based addresses; they are grouped anyway,
  to be safe.
- **Overlap checks.** Zero ids, groups and key values are shared across splits. 54 full names recur
  across splits with different birth dates; they are counted, not grouped. The manifest is
  `artifacts/split_manifest.json`.
- **Generator artefact.** 67 passport numbers are two-element lists whose second element (`remove`,
  `add`, `replace`, `swap`) names the generator's perturbation. Grouping and the classifier use only
  the passport-like element; the tag never enters a model input.

## Baselines

| Baseline | Definition | Parity check |
|---|---|---|
| `majority` | most frequent training label | — |
| `original` | The team's competition stages 1–2: `account_valid.py` field equality across passport, profile and account form, then the MRZ check from `predict.ipynb` ([team repository, commit `493f17c`](https://github.com/Jerryisqx/datathon2025/tree/493f17c42d77749414206fbca1dec0383e741e27)); Accept otherwise. Stage 3 (DeepSeek) needs an API credential, and stage 4 needs a random-forest file that is not in the repository, so neither can run offline. | Stage 1 reproduces the team's `validation_results.csv` on all 10,000 clients with 0 disagreements. On the whole archive it catches 2,565 of 4,992 Rejects and rejects 0 Accepts, matching the preliminary audit. |
| `reference` | Independent reimplementation of the 17 runnable rules of the challenge winner's rule cascade, in the reference order, with the reference loader's handling of list-valued passport numbers. Five rules are skipped because their country, currency and nationality tables are not in that repository. | On the whole archive it catches 4,005 of 4,992 Rejects and rejects 0 Accepts, matching the audit. |

The winner's published combined validation accuracy counts every rule rejection as correct. Here
every final prediction is scored against its label.

## The evidence classifier

1. **Structured checks** across passport, profile and account form:
   - identity: names, passport number, each MRZ component, birth date, gender, nationality, passport dates;
   - contact: address components, domicile, e-mail, phone; currency;
   - completeness of mandatory fields and formats;
   - categorical vocabularies learned from training Accepts;
   - internal sums and chronology;
   - plausibility: positive salaries, savings relative to salary earned, minimum ages, passport validity length per country;
   - small lookups learned from training Accepts: passport country to code and nationality, domicile to currency.
2. **Narrative extraction.** About 150 sentence templates cover 100% of the text of the training
   descriptions. Every extracted value keeps its section and character span. Sentences outside the
   templates are kept as residue. A small cue lexicon reads investment-attitude sentences in unseen
   wordings.
3. **Typed comparisons** of the narrative against the profile:
   - integers for years, ages and career length (reference date 2025-04-01, learned from the training data);
   - decimals for amounts, so "2,670,000.00 DKK" equals 2670000;
   - normalised identities for names, schools, employers, positions and places;
   - categorical mapping for marital status;
   - polarity of attitude statements against the risk and experience scales.
4. **Outcomes.** Each comparison returns one of:
   - *contradiction*: both sides present, values differ;
   - *invalid*: implausible or out-of-vocabulary value;
   - *absent*: one side missing, including a blank slot left in a description sentence;
   - *ambiguous*: the comparison is not reliable;
   - *consistent*.
5. **Decision.**
   - Reject when the client has a contradiction, invalid or absent item from a check family whose
     Reject share on train is at least 0.99, with at least 3 training cases.
   - Otherwise, any remaining flagged item makes the client a review case. In practice this is an
     expired passport, which occurs in Accepts and Rejects alike.
   - Review cases map to **Accept**. This mapping was declared before scoring: rejecting needs a
     decisive item, and train review cases were 96 Accepts and 3 Rejects.
   - All other clients are accepted.

Example output for the fabricated clients in `examples/synthetic_clients`
(`python -m onboarding explain --input examples/synthetic_clients`):

```
client_9000001: Reject (status: reject; decided by: narrative.marital_status)
  - CONTRADICTION: narrative.marital_status  (categorical marital status)
      client_description.Family Background > statement: 'Alex Muster is married to Robin.' -> 'married' [chars 0-32]
      client_profile.marital_status: 'single'
  - CONTRADICTION: narrative.degree.year  (integer year)
      client_description.Education Background > year: '2012' -> 2012 [chars 133-137]
      client_profile.higher_education[0].graduation_year: 2014
  - ABSENT: narrative.inheritance.profession  (description slot left blank)
      client_description.Wealth Summary > prof: '' [chars 179-179]
      client_profile.inheritance_details.profession: 'Architect'

client_9000002: Accept (status: accept; decided by: all_checks_consistent)
  - 59 comparisons, none contradicted, absent or ambiguous
```

## Results

Held-out test split (1,999 clients; Reject is the positive class). The candidate was frozen before
the test split was scored for the first time; full table with train and dev in
`results/benchmark_final.md`.

| Method | Accuracy [95% CI] | TP | FP | TN | FN | Reject recall | Accept false rejections | Coverage | ms/client |
|---|---|---|---|---|---|---|---|---|---|
| majority | 50.08% [47.89, 52.26] | 0 | 0 | 1001 | 998 | 0.0% | 0.0% | 0.0% | <0.01 |
| original (team stages 1–2) | 76.34% [74.43, 78.15] | 525 | 0 | 1001 | 473 | 52.6% | 0.0% | 26.3% | 0.13 |
| reference (17 rules) | 91.00% [89.66, 92.17] | 818 | 0 | 1001 | 180 | 82.0% | 0.0% | 40.9% | 0.13 |
| **evidence classifier** | **97.80% [97.06, 98.36]** | **954** | **0** | **1001** | **44** | **95.6%** | **0.0%** | **98.8%** | 23 |

On the same clients, the candidate corrects 429 of the original baseline's errors (+21.46 points)
and 136 of the reference baseline's (+6.80 points). Neither baseline is right on any client the
candidate gets wrong (exact McNemar p < 1e-40 in both cases). Every method has 0% Accept false
rejections, so the recall comparison is already at a matched false-rejection rate. Coverage is the
share of clients decided by a fired rule or by evidence, including an all-consistent Accept, rather
than by a default label or a review mapping. The candidate's 1.25% review cases on test are 25
Accepts with expired passports. The candidate takes 120 s to fit on train; the rule baselines need
no fitting. No method makes paid inference calls.

Ablations on the dev split (all fitted on train) show what helped:

| Variant | Dev accuracy | Change |
|---|---|---|
| evidence classifier | 97.75% | — |
| structured checks only | 91.30% | −6.45 |
| narrative checks only | 81.00% | −16.75 |
| without plausibility checks | 97.35% | −0.40 |
| without learned lookups | 97.65% | −0.10 |
| reject on every contradiction (no training filter) | 96.05% | −1.70 |
| absent evidence never rejects | 94.15% | −3.60 |
| review cases mapped to Reject | 96.05% | −1.70 |
| reference rules first, then narrative checks | 96.75% | −1.00 |

Error patterns, the experiment log and the reasons for choosing this design are in
[`docs/ERROR_PATTERNS_AND_EXPERIMENTS.md`](docs/ERROR_PATTERNS_AND_EXPERIMENTS.md).

## What the remaining errors look like

- **Both directions of the inconsistency hypothesis.** On test, 25 of 1,001 Accepts carry a
  discrepancy, all of them expired passports, which never cause a rejection. 44 of 998 Rejects
  carry none.
- **Those 44 Rejects are the only test errors.** No check, value range, category pair or contact
  cue tried on train separates such cases from Accepts, and the reference rules catch almost none
  of them either.
- **No false rejections** on train, dev or test.

## Limitations

- **Generator-specific templates.** The narrative extractor is written for this generator's
  sentences. A new phrasing becomes residue, which leads to review and then Accept unless the
  attitude cue lexicon covers it. Real descriptions would need another extractor, for example an
  LLM that must cite a supporting span for every value, followed by the same typed comparisons.
- **Learned conventions.** Vocabularies, passport validity periods, the savings bound, the lookups
  and the 0.99 reliability cut-off are learned from training Accepts. They encode this dataset's
  conventions, not banking policy.
- **Undetectable Rejects.** About 4–6% of Rejects carry no detectable discrepancy and are accepted.
- **Expired passports.** They are only flagged for review, because the labels do not treat expiry
  as a reason to reject. A production system would escalate them.
- **Runtime.** The classifier is about 150 times slower than the rule baselines: about 20 ms per
  client, mostly template matching. It is still fast enough for a 1,000-client evaluation set.
- **Labels.** Results cover the labelled challenge records only; the challenge's 1,000-client
  evaluation set has no public labels.

## Files

| Path | Content |
|---|---|
| `onboarding/` | CLI, loader, split, baselines, evidence classifier, export validation |
| `analysis/` | saved diagnostic scripts E0–E14, cited in the docs |
| `results/` | shareable tables and aggregate statistics, without client identifiers |
| `artifacts/` | split manifest (lists client ids) and freeze record; prediction exports and per-client decisions are regenerated by the benchmark and kept out of git |
| `examples/synthetic_clients/` | two fabricated clients for demonstrations |
| `account_valid.py`, `predict.ipynb`, `report.md`, `unzip.py`, `DesparatelyDeepSeek.csv` | original competition code, report and submission file, in the team repository [Jerryisqx/datathon2025 at commit `493f17c`](https://github.com/Jerryisqx/datathon2025/tree/493f17c42d77749414206fbca1dec0383e741e27); ported, not imported, by `onboarding/baselines/original.py` |

---

## Original challenge description

### Introduction
Private banks face a crucial challenge in ensuring that client onboarding processes are efficient, secure, and compliant with regulatory requirements. Manual verification of client data can be time-consuming and prone to errors, leading to delayed or incorrect onboarding decisions.

### Challenge Objective
In this 24-hour datathon challenge, participants will develop an automated solution to verify the consistency of client data and predict whether a client should be accepted or rejected based on their profile information.

### Dataset Description
Participants will be provided with a training dataset consisting of 10,000 client profiles, each comprising five JSON documents:

* passport.json: Client identification details
* client_profile.json: Demographic and personal information
* account_form.json: Account opening details
* client_description.json: KYC description of a client
* label.json: Binary label indicating whether the client data is consistent and acceptable (Accept) or not (Reject)

### Task
Using the provided training dataset, participants must develop a machine learning model or algorithm that can automatically verify the consistency of client data and predict the corresponding label.

### Evaluation Dataset
After the development period, participants will receive a separate evaluation dataset consisting of 1,000 client profiles, each with four JSON documents (passport, client_profile, account_form, and client_description). Their task is to apply their solution to these new client profiles and generate a CSV file with two columns (no header, no index):

* client_id: Unique identifier for each client
* label: Predicted binary label (Accept or Reject) indicating whether the client data is consistent and acceptable

### Deliverables
A single CSV file containing the predicted labels for the 1,000 client profiles in the evaluation dataset   
Codebase with solution   
Presentation describing the approach, methodology, and any insights gained during the challenge (5 minutes)

### Description of Repository
Following files are available in repository:

* datathon.zip - archive with 10,000 clients. Each client is a separate archive, consisting of five files mentioned
  * this archive is split into four parts, named datathon_part[i].zip
* solution.csv - template CSV file to show the shape of expected solution delivered for evaluation set
* evaluation.zip - archive with 1,000 clients. Each client is a separate archive, consisting of four files mentioned
  * this file will be submitted shortly before end of the challenge

### Evaluation of Solution
Solution provided will be evaluated according to following criteria:
* accuracy in provided solution file
* solution design criteria like efficiency, novelty, elegance and applicability within the banking sector
* presentation of the solution

### Hand-in
To evaluate prediction score, classification labels have to be provided in the same format as in the provided example. Name your submission csv file as "<team_name>.csv". Please fork this repository, start developing your project, and ensure your final submission, including your code, is uploaded to your forked repository **before Sunday 12:00pm**, as this will be used to evaluate your solution.

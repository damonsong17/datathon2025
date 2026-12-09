# Julius Baer Client Onboarding Challenge

ETH Analytics Club Datathon 2025 · Team DesparatelyDeepSeek · Post-competition extension

## Introduction

Onboarding records can disagree across passports, account forms, client profiles, and free-text
descriptions. This offline solution checks those records together and produces an Accept or Reject
decision with the evidence behind each rejection.

## Challenge Objective

Detect inconsistencies within and across a client's documents and predict the challenge label.
The classifier combines structured checks with values extracted from narrative spans. It compares
dates, amounts, and identities in their respective formats and learns which checks can justify
a rejection from the training split.

## Dataset Description

The four `datathon_part*.zip` archives contain 10,000 labelled challenge clients. Each client has:

| Document | Contents |
| --- | --- |
| `passport.json` | Identification and machine-readable zone (MRZ) |
| `client_profile.json` | Structured client profile |
| `account_form.json` | Account-opening details |
| `client_description.json` | Narrative client description |
| `label.json` | Accept or Reject label for fitting and evaluation |

The benchmark uses a grouped train, development, and test split of 6,001, 2,000, and 1,999 clients.
The loader keeps labels separate from the four documents passed to the classifier.

## Task

Run the submission entry point with Python 3.9 or later. It uses the standard library and fits
the classifier offline from the included training records.

```sh
python predict.py --input evaluation.zip
```

To inspect a decision or reproduce the benchmark:

```sh
python -m onboarding explain --input examples/synthetic_clients
python -m onboarding benchmark --final
python -m unittest discover -s tests
```

## Evaluation Dataset

The challenge specified a separate `evaluation.zip` with 1,000 unlabelled clients. Supply that
archive separately to produce competition-format predictions. The post-competition benchmark
scores a held-out portion of the 10,000 labelled records.

## Deliverables

- `predict.py` runs the solution and exports the team submission CSV for a supplied evaluation set.
- [Technical report](report.md) describes the classifier, evidence output, ablations, and limitations.
- [Benchmark results](results/benchmark_final.md) record the train, development, and held-out scores.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `predict.py` | Submission entry point |
| `solution.csv` | Organiser-provided example of the required CSV format |
| `onboarding/` | Offline classifier, data loader, evaluation, and export validation |
| `artifacts/` | Grouped split manifest and frozen benchmark configuration |
| `analysis/`, `docs/`, `results/` | Diagnostics, experiment notes, and aggregate results |
| `examples/synthetic_clients/` | Fabricated cases for inspecting evidence |
| `validation_results.csv` | Original stage-one outputs used for the parity check |
| `legacy/` | Archived feature experiments and intermediate client-ID list |

The [original team submission](https://github.com/Jerryisqx/datathon2025/tree/493f17c42d77749414206fbca1dec0383e741e27)
contains the competition code, report, and submitted predictions.

## Evaluation of Solution

| Method | Held-out accuracy | Reject recall | False rejections |
| --- | ---: | ---: | ---: |
| Original team structured and MRZ checks | 76.34% | 52.61% | 0 / 1,001 |
| Reference rule subset | 91.00% | 81.96% | 0 / 1,001 |
| Evidence classifier | **97.80%** | **95.59%** | **0 / 1,001** |

All three methods were scored on the same 1,999 clients after the competition. The classifier
uses narrative templates and conventions specific to this dataset. See the [technical report](report.md)
for scope and limitations.

## Hand-in

The default output is `DesparatelyDeepSeek.csv`, following the original `<team_name>.csv`
convention. It contains one `client_N;Accept` or `client_N;Reject` row per input client, in numeric
client-ID order, with CRLF line endings and no header or index. To select another output path,
pass `--out`.

```sh
python predict.py --input evaluation.zip --out DesparatelyDeepSeek.csv
```

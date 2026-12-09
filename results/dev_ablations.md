# Benchmark on train, dev

Python 3.9.1 on Windows-10-10.0.26100-SP0; dataset load 5.1 s (shared by all methods, not included below). Reject is the positive class. Coverage is the share of clients decided by an explicit rule or evidence outcome rather than a default label or a review mapping. Runtime is single-process wall clock for fit plus prediction.

| Method | Split | n | Accuracy % [95% CI] | TP | FP | TN | FN | Reject recall % | Accept false-rejection % | Coverage % | Runtime s | ms/client | Export valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | train | 6001 | 50.07 [48.81, 51.34] | 0 | 0 | 3005 | 2996 | 0.00 | 0.00 | 0.00 | 0.01 | 0.002 | yes |
| majority | dev | 2000 | 50.10 [47.91, 52.29] | 0 | 0 | 1002 | 998 | 0.00 | 0.00 | 0.00 | 0.01 | 0.003 | yes |
| original | train | 6001 | 75.47 [74.37, 76.54] | 1524 | 0 | 3005 | 1472 | 50.87 | 0.00 | 25.40 | 0.92 | 0.153 | yes |
| original | dev | 2000 | 75.90 [73.98, 77.72] | 516 | 0 | 1002 | 482 | 51.70 | 0.00 | 25.80 | 0.28 | 0.139 | yes |
| reference | train | 6001 | 89.84 [89.04, 90.57] | 2386 | 0 | 3005 | 610 | 79.64 | 0.00 | 39.76 | 0.80 | 0.133 | yes |
| reference | dev | 2000 | 90.15 [88.77, 91.38] | 801 | 0 | 1002 | 197 | 80.26 | 0.00 | 40.05 | 0.28 | 0.139 | yes |
| candidate | train | 6001 | 96.93 [96.47, 97.34] | 2812 | 0 | 3005 | 184 | 93.86 | 0.00 | 98.35 | 143.05 | 3.774 | yes |
| candidate | dev | 2000 | 97.75 [97.00, 98.31] | 953 | 0 | 1002 | 45 | 95.49 | 0.00 | 98.00 | 160.15 | 19.874 | yes |
| ablate_structured_only | train | 6001 | 90.82 [90.06, 91.52] | 2445 | 0 | 3005 | 551 | 81.61 | 0.00 | 98.22 | 8.41 | 0.674 | yes |
| ablate_structured_only | dev | 2000 | 91.30 [89.98, 92.46] | 824 | 0 | 1002 | 174 | 82.57 | 0.00 | 97.70 | 5.74 | 0.686 | yes |
| ablate_narrative_only | train | 6001 | 81.79 [80.79, 82.74] | 1903 | 0 | 3005 | 1093 | 63.52 | 0.00 | 99.98 | 33.28 | 2.797 | yes |
| ablate_narrative_only | dev | 2000 | 81.00 [79.22, 82.66] | 618 | 0 | 1002 | 380 | 61.92 | 0.00 | 100.00 | 22.18 | 2.842 | yes |
| ablate_no_plausibility | train | 6001 | 96.50 [96.01, 96.94] | 2786 | 0 | 3005 | 210 | 92.99 | 0.00 | 98.30 | 46.60 | 4.045 | yes |
| ablate_no_plausibility | dev | 2000 | 97.35 [96.55, 97.97] | 945 | 0 | 1002 | 53 | 94.69 | 0.00 | 97.95 | 30.09 | 3.881 | yes |
| ablate_no_lookups | train | 6001 | 96.82 [96.34, 97.23] | 2805 | 0 | 3005 | 191 | 93.62 | 0.00 | 98.33 | 51.40 | 3.933 | yes |
| ablate_no_lookups | dev | 2000 | 97.65 [96.89, 98.23] | 951 | 0 | 1002 | 47 | 95.29 | 0.00 | 98.00 | 35.69 | 3.947 | yes |
| ablate_no_filter | train | 6001 | 95.38 [94.82, 95.89] | 2815 | 96 | 2909 | 181 | 93.96 | 3.19 | 100.00 | 49.00 | 4.363 | yes |
| ablate_no_filter | dev | 2000 | 96.05 [95.10, 96.82] | 956 | 37 | 965 | 42 | 95.79 | 3.69 | 100.00 | 30.48 | 3.832 | yes |
| ablate_absent_review | train | 6001 | 93.70 [93.06, 94.29] | 2618 | 0 | 3005 | 378 | 87.38 | 0.00 | 95.12 | 49.76 | 3.867 | yes |
| ablate_absent_review | dev | 2000 | 94.15 [93.03, 95.10] | 881 | 0 | 1002 | 117 | 88.28 | 0.00 | 94.40 | 36.44 | 4.942 | yes |
| ablate_review_reject | train | 6001 | 95.38 [94.82, 95.89] | 2815 | 96 | 2909 | 181 | 93.96 | 3.19 | 98.35 | 46.89 | 4.074 | yes |
| ablate_review_reject | dev | 2000 | 96.05 [95.10, 96.82] | 956 | 37 | 965 | 42 | 95.79 | 3.69 | 98.00 | 29.82 | 3.686 | yes |
| cascade_reference_then_narrative | train | 6001 | 95.90 [95.37, 96.37] | 2750 | 0 | 3005 | 246 | 91.79 | 0.00 | 100.00 | 28.48 | 1.859 | yes |
| cascade_reference_then_narrative | dev | 2000 | 96.75 [95.88, 97.44] | 933 | 0 | 1002 | 65 | 93.49 | 0.00 | 100.00 | 21.18 | 1.929 | yes |

## Paired comparisons

| Split | Candidate | Reference | Accuracy change (pp) | Only reference correct | Only candidate correct | Exact McNemar p |
|---|---|---|---|---|---|---|
| train | candidate | majority | +46.86 | 0 | 2812 | 0 |
| train | candidate | original | +21.46 | 0 | 1288 | 0 |
| train | candidate | reference | +7.10 | 0 | 426 | 1.2e-128 |
| train | candidate | ablate_structured_only | +6.12 | 0 | 367 | 6.7e-111 |
| train | candidate | ablate_narrative_only | +15.15 | 0 | 909 | 4.6e-274 |
| train | candidate | ablate_no_plausibility | +0.43 | 0 | 26 | 3e-08 |
| train | candidate | ablate_no_lookups | +0.12 | 0 | 7 | 0.016 |
| train | candidate | ablate_no_filter | +1.55 | 3 | 96 | 5.1e-25 |
| train | candidate | ablate_absent_review | +3.23 | 0 | 194 | 8e-59 |
| train | candidate | ablate_review_reject | +1.55 | 3 | 96 | 5.1e-25 |
| train | candidate | cascade_reference_then_narrative | +1.03 | 0 | 62 | 4.3e-19 |
| dev | candidate | majority | +47.65 | 0 | 953 | 2.6e-287 |
| dev | candidate | original | +21.85 | 0 | 437 | 5.6e-132 |
| dev | candidate | reference | +7.60 | 0 | 152 | 3.5e-46 |
| dev | candidate | ablate_structured_only | +6.45 | 0 | 129 | 2.9e-39 |
| dev | candidate | ablate_narrative_only | +16.75 | 0 | 335 | 2.9e-101 |
| dev | candidate | ablate_no_plausibility | +0.40 | 0 | 8 | 0.0078 |
| dev | candidate | ablate_no_lookups | +0.10 | 0 | 2 | 0.5 |
| dev | candidate | ablate_no_filter | +1.70 | 3 | 37 | 1.9e-08 |
| dev | candidate | ablate_absent_review | +3.60 | 0 | 72 | 4.2e-22 |
| dev | candidate | ablate_review_reject | +1.70 | 3 | 37 | 1.9e-08 |
| dev | candidate | cascade_reference_then_narrative | +1.00 | 0 | 20 | 1.9e-06 |

Methods:

- `majority`: Predicts the most frequent training label for every client.
- `original`: Team submission stages 1-2: cross-document field equality, then MRZ check; otherwise Accept.
- `reference`: Runnable 17-rule subset of the challenge winner's rule cascade, reference order; otherwise Accept.
- `candidate`: Evidence classifier: typed structured checks plus span-grounded narrative checks; reject on contradiction/invalid evidence from check families with training Reject share >= 0.99; review cases -> Accept.
- `ablate_structured_only`: Candidate with structured checks only.
- `ablate_narrative_only`: Candidate with narrative checks only.
- `ablate_no_plausibility`: Candidate without plausibility checks (zero salary, savings ratio, passport validity length).
- `ablate_no_lookups`: Candidate without the lookups learned from training Accepts.
- `ablate_no_filter`: Candidate rejecting on every contradiction/invalid item (no training filter).
- `ablate_absent_review`: Candidate where absent evidence never rejects (always review -> Accept).
- `ablate_review_reject`: Candidate mapping review cases to Reject.
- `cascade_reference_then_narrative`: Reference 17-rule subset first, then the candidate's narrative checks only.

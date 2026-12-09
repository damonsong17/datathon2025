# Held-out benchmark (post-competition extension)

Python 3.9.1 on Windows-10-10.0.26100-SP0; reading the archives took 5.0 s (shared by all methods, not included below). Reject is the positive class. Coverage is the share of clients decided by an explicit rule firing or by evidence (including an all-consistent Accept), rather than by a default label or a review mapping. Fit is done once per method on the training split; prediction time is single-process wall clock for the split. No method makes paid inference calls (cost 0).

| Method | Split | n | Accuracy % [95% CI] | TP | FP | TN | FN | Reject recall % | Accept false-rejection % | Coverage % | Fit s | Predict s | ms/client | Export valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | train | 6001 | 50.07 [48.81, 51.34] | 0 | 0 | 3005 | 2996 | 0.00 | 0.00 | 0.00 | 0.0 | 0.01 | 0.00 | yes |
| majority | dev | 2000 | 50.10 [47.91, 52.29] | 0 | 0 | 1002 | 998 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 0.00 | yes |
| majority | test | 1999 | 50.08 [47.89, 52.26] | 0 | 0 | 1001 | 998 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 0.00 | yes |
| original | train | 6001 | 75.47 [74.37, 76.54] | 1524 | 0 | 3005 | 1472 | 50.87 | 0.00 | 25.40 | 0.0 | 0.93 | 0.15 | yes |
| original | dev | 2000 | 75.90 [73.98, 77.72] | 516 | 0 | 1002 | 482 | 51.70 | 0.00 | 25.80 | 0.0 | 0.26 | 0.13 | yes |
| original | test | 1999 | 76.34 [74.43, 78.15] | 525 | 0 | 1001 | 473 | 52.61 | 0.00 | 26.26 | 0.0 | 0.27 | 0.13 | yes |
| reference | train | 6001 | 89.84 [89.04, 90.57] | 2386 | 0 | 3005 | 610 | 79.64 | 0.00 | 39.76 | 0.0 | 0.73 | 0.12 | yes |
| reference | dev | 2000 | 90.15 [88.77, 91.38] | 801 | 0 | 1002 | 197 | 80.26 | 0.00 | 40.05 | 0.0 | 0.31 | 0.15 | yes |
| reference | test | 1999 | 91.00 [89.66, 92.17] | 818 | 0 | 1001 | 180 | 81.96 | 0.00 | 40.92 | 0.0 | 0.25 | 0.13 | yes |
| candidate | train | 6001 | 96.93 [96.47, 97.34] | 2812 | 0 | 3005 | 184 | 93.86 | 0.00 | 98.35 | 120.0 | 22.65 | 3.77 | yes |
| candidate | dev | 2000 | 97.75 [97.00, 98.31] | 953 | 0 | 1002 | 45 | 95.49 | 0.00 | 98.00 | 120.0 | 41.26 | 20.63 | yes |
| candidate | test | 1999 | 97.80 [97.06, 98.36] | 954 | 0 | 1001 | 44 | 95.59 | 0.00 | 98.75 | 120.0 | 46.01 | 23.01 | yes |

## Paired comparisons

| Split | Candidate | Reference | Accuracy change (pp) | Only reference correct | Only candidate correct | Exact McNemar p |
|---|---|---|---|---|---|---|
| train | candidate | majority | +46.86 | 0 | 2812 | 0 |
| train | candidate | original | +21.46 | 0 | 1288 | 0 |
| train | candidate | reference | +7.10 | 0 | 426 | 1.2e-128 |
| dev | candidate | majority | +47.65 | 0 | 953 | 2.6e-287 |
| dev | candidate | original | +21.85 | 0 | 437 | 5.6e-132 |
| dev | candidate | reference | +7.60 | 0 | 152 | 3.5e-46 |
| test | candidate | majority | +47.72 | 0 | 954 | 1.3e-287 |
| test | candidate | original | +21.46 | 0 | 429 | 1.4e-129 |
| test | candidate | reference | +6.80 | 0 | 136 | 2.3e-41 |

Methods:

- `majority`: Predicts the most frequent training label for every client.
- `original`: Team submission stages 1-2: cross-document field equality, then MRZ check; otherwise Accept.
- `reference`: Runnable 17-rule subset of the challenge winner's rule cascade, reference order; otherwise Accept.
- `candidate`: Evidence classifier: typed structured checks plus span-grounded narrative checks; reject on contradiction/invalid evidence from check families with training Reject share >= 0.99; review cases -> Accept.

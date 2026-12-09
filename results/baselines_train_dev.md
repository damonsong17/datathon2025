# Benchmark on train, dev

Python 3.9.1 on Windows-10-10.0.26100-SP0; dataset load 4.1 s (shared by all methods, not included below). Reject is the positive class. Coverage is the share of clients decided by an explicit rule or evidence outcome rather than a default label or a review mapping. Runtime is single-process wall clock for fit plus prediction.

| Method | Split | n | Accuracy % [95% CI] | TP | FP | TN | FN | Reject recall % | Accept false-rejection % | Coverage % | Runtime s | ms/client | Export valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | train | 6001 | 50.07 [48.81, 51.34] | 0 | 0 | 3005 | 2996 | 0.00 | 0.00 | 0.00 | 0.01 | 0.001 | yes |
| majority | dev | 2000 | 50.10 [47.91, 52.29] | 0 | 0 | 1002 | 998 | 0.00 | 0.00 | 0.00 | 0.00 | 0.001 | yes |
| original | train | 6001 | 75.47 [74.37, 76.54] | 1524 | 0 | 3005 | 1472 | 50.87 | 0.00 | 25.40 | 0.74 | 0.123 | yes |
| original | dev | 2000 | 75.90 [73.98, 77.72] | 516 | 0 | 1002 | 482 | 51.70 | 0.00 | 25.80 | 0.25 | 0.126 | yes |
| reference | train | 6001 | 89.84 [89.04, 90.57] | 2386 | 0 | 3005 | 610 | 79.64 | 0.00 | 39.76 | 0.68 | 0.113 | yes |
| reference | dev | 2000 | 90.15 [88.77, 91.38] | 801 | 0 | 1002 | 197 | 80.26 | 0.00 | 40.05 | 0.25 | 0.124 | yes |

Methods:

- `majority`: Predicts the most frequent training label for every client.
- `original`: Team submission stages 1-2: cross-document field equality, then MRZ check; otherwise Accept.
- `reference`: Runnable 17-rule subset of the challenge winner's rule cascade, reference order; otherwise Accept.

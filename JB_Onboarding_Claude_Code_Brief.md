# Julius Baer onboarding challenge extension

Extend my team's existing Julius Baer Client Onboarding submission in the current working repository. Build an accurate classifier whose decisions a reviewer can trace to concrete evidence in the client's records. Choose the architecture after inspecting the data and testing your own hypotheses. Use the winning Pepas approach as an optional source of ideas and a benchmark where useful.

- [My team's original submission](https://github.com/Jerryisqx/datathon2025/tree/493f17c42d77749414206fbca1dec0383e741e27)
- [Pepas, the Julius Baer challenge winner](https://github.com/JP-Amboage/datathon2025/tree/c29c47e56083b4ee5eae195ebc1c1af84a759589)

Preserve my team's original competition artifacts as the baseline. Implement any ideas drawn from Pepas independently. Keep their code, prose, slides, predictions, and model artifacts out of the implementation and deliverables. The project README can describe the methods and results without naming individual Pepas authors. Keep the reference link in this task brief.

## How our team approached the challenge

Our early predictions hovered around 50% accuracy, as I recall. Inspecting individual examples suggested that Reject labels often coincided with disagreements between records for the same client. Screening for those disagreements improved our predictions. We then tried using DeepSeek to extract facts from the unstructured client narrative into the dataset's existing field template, compare the extracted values with the structured records, and screen for further inconsistencies. The prototype showed some promise, and the competition ended before we could finish and properly evaluate it. Treat cross-document inconsistency as a hypothesis to check against both Accept and Reject cases. The early accuracy is a recollection and needs a reproducible baseline before it is used as a comparison.

## What the preliminary audit established

Both repositories have identical copies of the four archives containing 10,000 labelled challenge records. Running the original structured checks and MRZ stage on those records found 2,565 of 4,992 Reject cases. A runnable subset of 17 Pepas rules found 4,005 of 4,992 Reject cases. Both rejected zero of the 5,008 labelled Accept cases in this diagnostic. Five additional Pepas rules require country, currency or nationality CSVs missing from the repository. These are whole-archive diagnostics. Pepas's reported 94.5% is a historical result on a different basis.

Pepas pairs structured facts with narrative sections, encodes seven pairs per client with RoBERTa-MNLI hidden representations, and classifies cases remaining after rules with attention pooling and an MLP. The public training script expects local embeddings and a missing checkpoint. Its combined validation calculation counts every rule rejection as correct. In the new evaluator, score every final prediction against its label.

## First working deliverable

1. Add a local CLI that reads the nested ZIP archives, separates labels from inference inputs, validates unique client IDs, and records a reproducible train/development/test split. Group identifiable variants of the same underlying case where possible. Record the grouping assumptions and overlap checks.
2. Run a majority-class baseline and my team's original structured/MRZ baseline. The runnable Pepas rule subset is an optional additional comparator. If you reimplement it, preserve the reference rule order for parity checks and document gaps due to missing lookup data.
3. Produce a table on the same split for all runnable baselines. Report accuracy, the full confusion matrix, Reject recall, Accept false-rejection rate, coverage, and runtime. Treat Reject as the positive class. Validate that exports contain exactly one prediction per expected client ID and match the challenge template. The baseline CLI must work offline without a model checkpoint or API credential.

## Investigate prediction accuracy and explainability

Once the baselines run, analyse development-set errors. Sample both missed Rejects and falsely rejected Accepts. Group them by observable failure mode and check which discrepancies actually predict the labels. Look at both directions of the hypothesis by measuring how often Accepts contain a discrepancy and how often Rejects lack one. Propose, implement, and test the most promising ideas yourself. A single evidence-based classifier, a rules-and-model cascade, and a different design are all valid choices. Use an ablation or a controlled comparison to identify what helped.

For any design, make it possible to inspect why representative cases passed or failed. For a cross-document discrepancy, show the two source fields or narrative spans, their normalised values where relevant, and the comparison that affected the decision. Distinguish absent information, ambiguous information, and an explicit contradiction. If you extend the DeepSeek approach, require extracted values to point to a supporting span and use typed comparisons for dates, years, amounts, and identities, where applicable. Define how review cases map to Accept or Reject before scoring the challenge format.

Use accuracy as the primary development metric. Check how each gain affects Reject recall, Accept false-rejection rate, and runtime. When performance is comparable, prefer the simpler design with clearer evidence for individual decisions. If a threshold change drives the gain, also compare Reject recall at a matched or predeclared Accept false-rejection rate where feasible. Use only information available at prediction time. Keep label-derived features, submission predictions, and artifacts tied to the dataset generator out of the model inputs. Fit on training data and choose methods and thresholds on development data. Freeze the candidate before running the held-out test with the baselines, then report the measured accuracy change in percentage points and the underlying error counts. State the trade-offs and report any gain you can verify.

Measure model cost only for actual paid inference. Keep client identifiers and source documents local to the evaluation harness. Use redacted or synthetic examples in shared outputs and avoid credentials from legacy notebooks.

## Handoff

Deliver one command to reproduce the benchmark, a split manifest, a results table, and a concise README explaining the original baseline, the new implementation, and its limitations. Include a short record of the error patterns, experiments run, and why the final candidate was selected. Report results measured on this implementation as a post-competition extension.

## Git workflow

Leave the changes and verification results in the local working tree. Commit or push only if I explicitly request that action. Use my existing Git author and committer configuration for any requested commit. Do not change Git identity settings, add Claude or Anthropic as author, committer, or co-author, or add an AI-generated commit trailer.

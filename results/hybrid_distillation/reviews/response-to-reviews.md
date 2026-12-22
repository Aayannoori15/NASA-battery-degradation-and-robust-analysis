# Response to the two reviews of the first draft

Both reviews were done by AI agents with no knowledge of how the draft was written. Decisions below were made by Claude for the authors to confirm.

## 2026-12-22 review | constructive | Major revision
## 2026-12-22 review | adversarial | Major revision; primary result holds, no train/test leakage found

| Issue | Raised by | Decision | What changed |
|---|---|---|---|
| Deep teacher not shown necessary | Both | Accepted | Added perceptron teacher and monotone LightGBM. Perceptron came close; claim about architecture narrowed |
| "Physics" not separated from any learning on unlabelled cells | Both | Accepted | Added a non-physics consistency loss. It worked nearly as well, so the main explanation was rewritten |
| "Two thirds" fragile | Adversarial | Accepted | Now 62% with run-level interval 32-134% |
| Setup changed after the plan was committed | Both | Accepted | Disclosed in Methods and in the plan |
| Prior work overstated; semi-supervised work missing | Constructive | Accepted | Claims limited to papers examined; two semi-supervised papers added, from abstracts or search extracts |
| Dependence on labelled draw | Both | Accepted | Per-repeat results in text; run-level interval in abstract |
| NASA cause overstated; "constant 17 pp" wrong | Adversarial | Accepted | Reworded; training fit saved in `tables/nasa_training_fit.csv`; no-CNN and Huber results reported |
| Leakage not isolated | Adversarial | Accepted | Two controls added; leak now measured alone |
| Label supply confounded with unlabelled supply | Adversarial | Accepted as a stated limit | Not re-run |
| Scarce "ensemble" not an ensemble | Adversarial | Accepted | Removed for scarce labels |
| Coverage metric mismatched (80%) | Adversarial | Accepted | Now 90% of cycles per cell |
| Six number mismatches | Adversarial | Accepted | Corrected |
| Tail error, label cost, RAM, NASA settings | Both | Accepted | Added |
| Per-dataset split table; intervals in Fig. 3 | Constructive | Deferred | Split sizes are in `tables/split_sizes.csv` |
| More labelled draws | Constructive | Deferred | Worth doing before submission |

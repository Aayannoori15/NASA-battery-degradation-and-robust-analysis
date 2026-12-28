# Changelog

## 28 December 2026 (second update): clearer methods, safer reruns
No model was retrained and no published number changed. See `docs/review_response_3.md`.
- Paper: which cells a teacher sees, where the inputs come from, how RUL was trained, what counts as a rise in SOH, and what is known about the released models.
- NASA analysis and figures read one run name, need all 15 cells with matching records, and refuse tables from another run. Figures store their run.
- Benchmark analysis writes the per-cell errors itself and passes that file to the paired RUL comparison. Stale files are refused. Benchmark predictions moved to `results/benchmark/predictions/run1/`.

## 28 December 2026: statistics corrected, paper simplified
No model was retrained. See `docs/review_response_2.md`.
- Benchmark RUL models are compared only on matched cells, folds and seeds (`paired_rul.py`). The hybrid's advantage with few labels is 28.0 instead of 28.3 cycles.
- SOH rises are compared on the same pairs of cycles for every model and the measurements.
- Added a check of the two main NASA comparisons with an adjustment for two tests, and RUL without cycles whose capacity is faulty.
- `infer.py` rejects cycle numbers that are not whole and reports skipped charges.
- Paper rewritten in plainer language with a table of key terms; technical details moved to an appendix.

## 26 December 2026: third NASA run and revised paper
Made after a colleague's review of commit `2075d29`; see `docs/review_response.md`.
- Physics loss and recovery rates use exact 20-cycle pairs instead of 20 retained rows.
- Estimates start at the third usable window; one eligibility mask is used for training, validation, pseudo-labels, scoring and calibration.
- Look-ahead removed from the inputs: reference current, window cut-off, history and the capacity-test current. The version with the test current is kept as a laboratory sensitivity analysis.
- New experiment: calibration on nine cells never used for fitting.
- Bootstrap uses one stored set of resamples for all models. Coverage is reported per cell and pooled.
- C export rounds thresholds to single precision correctly; the directly trained LightGBM is exported too.
- Added tests, an inference example with input checks, pinned versions, data hashes and all splits.
- Benchmark code uses portable paths. Its inputs and splits did not change, so it was not rerun.
- Paper retitled and claims revised. The two earlier runs are kept in `results/nasa/first_run`, `results/nasa/second_run` and `results/predictions/second_run`.

## 24 December 2026: second NASA run
- Faulty capacity labels in B0033 removed; RUL trained with all known-life cells.

## 24 December 2026: first NASA run
- Project rebuilt around the hybrid model. The earlier robust-regression project moved to `previous_project/`.

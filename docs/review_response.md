# Response to the revision and rerun guide

Guide received 26 December 2026 on commit `2075d29`. Its numerical claims were checked against the stored files first: the 265 of 1,164 pairs over 20 cycles, 139 of 403 RUL pairs, the rescored errors and the dropout coverages were all reproduced.

| Point in the guide | Action |
|---|---|
| 1. 20 rows treated as 20 cycles | Fixed. Pairs are matched by original cycle number within a cell (`gap_pairs`), in the loss and in the recovery rates. The suggested tests are in `tests/`. Equation 1 and its units are explained in the paper. |
| 2. Estimates before the reference is complete | Fixed. Estimates start at the third usable window, with one mask for training, validation, pseudo-labels, scoring and calibration. |
| 2. Discharge current as input | Removed from the main analysis; reported as a laboratory sensitivity analysis. |
| 2. Charge normalisation, window cut-off, label filter | Fixed. Reference current from the first 60 s; no sample after the cut-off; every usable charge stays in the history and the quality check affects labels only. Tests change future samples, windows and capacities and confirm that earlier inputs stay the same. |
| 3. Coverage and guarantee | Main-run intervals are called exploratory. A separate experiment calibrates on nine cells never used for fitting. |
| 3. Table 4 denominators | Cell mean, pooled, share of cells and width are all reported; the cell mean is primary. |
| 3. RUL and 30 cycles | Described as a tolerance, not an interval. |
| 3. Bootstrap | One stored set of resamples for all comparisons and both end points; ablations also get Bonferroni-adjusted intervals. |
| 4. NASA rerun | All 15 cells, 3 seeds, five ablations, students, baselines and RUL repeated in a new folder with hashes and splits. The script now refuses to mix data or code versions. |
| 4. Benchmark | Audited and kept. No leading value is missing, so backward filling never acted. Batch grouping was wrong only on Windows; it now uses `pathlib`. Inputs and splits are identical before and after. |
| 5. Title, abstract, claims | Revised as suggested, with the new numbers. "Matched" and "equivalent" are gone. |
| 6. Deployment | 12 fitting and 3 checkpoint cells stated; direct model exported too; differences checked on real windows and beside thresholds; Figure 1 says "proposed". |
| 6. Reproducibility | Versions pinned, data sources and terms recorded, example with input checks, automated tests, changelog, portable commands. |

## A result that did not survive
The guide's draft text for Section 4.3 used the second run, where removing the indicators, Transformer or BiLSTM seemed to raise error. In the corrected run no component had a clear effect, so the paper does not make those claims.

## Still open
- **Board measurements** of flash, memory, latency and energy need hardware.
- **Full texts** of Wang 2026 (PINN-LTB), Qin 2026 and the other papers marked "not read in full" in `literature_guide.md` must be read by the authors before submission. A new web search on 26 December found further network-to-network distillation for batteries, but no distillation into boosted trees. Scopus and IEEE Xplore were not searched.
- **Contributions, funding, competing interests and the AI statement** need the authors' own wording and approval.
- **Data terms** of the NASA copy should be confirmed.
- **Default branch:** the README of `main` still describes the old project until `hybrid-model` is merged.
- **Release tag:** the paper cites commit `cb4bcc3`, which holds the code, results and models. Create a tagged GitHub release, and ideally a Zenodo archive with a DOI, at submission.

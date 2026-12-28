# Response to the third-run review

Review received 28 December 2026 on commit `2d4e6e3`. All its numbers were recomputed from the saved files and confirmed. No model was retrained.

| Point | Action |
|---|---|
| Pair RUL runs before averaging | Done in `experiments/benchmark/paired_rul.py`: 508 of 528 pairs, difference -27.99 cycles, 95% interval -42.3 to -14.6 (MIT +3.7, HUST -59.7). All other RUL contrasts were checked: the same 20 MIT results (fold 1, seed 0) are missing for all three LightGBM models, and nothing is missing with full labels. See `rul_coverage.csv`. |
| Sensitivity of the NASA intervals | 97.5% intervals added for the two main comparisons and reported in the abstract, results and appendix. The unadjusted intervals stay. |
| Traceable NASA counts | Appendix A.3. |
| RUL cycles with faulty capacity | Appendix A.4: 6 of 501 windows; without them 15.59 (hybrid) and 12.95 cycles (LightGBM). |
| Recovery on the same end points | Main text uses the matched spans (1,115 pairs); interval recomputed: 2.6 points, 0.4 to 5.8. |
| Interval results | The two calibration definitions are now one: runs in which at least 90% of the cycles are inside (43 and 38 of 45; the 90th-percentile score gives the same counts). The number of training cells is a column of the table. Full width and half-width are named. The abstract no longer compares the two coverages. |
| Rounding of the 30-cycle share | 88.5%, one decimal throughout. |
| Benchmark rows and targets | 310,705 rows and 72,786 targets, Appendix A.5. |
| RUL thresholds, smoothing, loss scale | Appendix A.2 and A.4; the loss has an explicit scale factor. |
| Three windows; teacher noise as explanation | Reworded as suggested. |
| Inference checks, README, tests | Done. New tests cover matched RUL pairs, recovery denominators, cycle numbers and skipped charges; the paper tests check rounding against the tables. |

## Left out of the paper to keep it short
Results that remain in `results/` but are no longer in the text: self-training, ridge regression, cross-validated intervals, resampling by training run, and the table of cells.

## Still open for the authors
Contributions, funding, competing interests and approval of the AI statement; reading Wang 2026 and Qin 2026 in full; a Scopus and IEEE Xplore search; the NASA data terms; merging into `main`; a tagged release; measurements on a device.

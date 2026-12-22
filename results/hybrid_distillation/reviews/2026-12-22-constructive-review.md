---
title: "Constructive Review — When does a deep teacher help battery health estimation?"
reviewer: peer-reviewer subagent
role: constructive
date: 2026-12-22
manuscript: paper/manuscript.tex
reporting_standard: TRIPOD+AI (in spirit) + ML reproducibility audit
---

## Summary
A careful, candid study with a well-chosen control and honest negative results. Headline numbers match the tables. The weakest important link is the step from "physics terms on unlabelled cells helped" to "a deep teacher is worth its cost"; prior-work claims also exceed what was read.

## Major Issues
1. **The deep teacher is not shown to be necessary** (Abstract, last sentence; Sec. 4.3; Discussion para. 1). Sec. 4.3 finds that no block matters, and only the monotone term acts on XJTU and TJU, which have no RUL labels; TJU shows the largest gain. Missing: (a) LightGBM with a monotone constraint on cycle number; (b) a small MLP teacher with the same physics terms. **Fix:** run both at eight labels. Otherwise list this as a limitation and soften the last abstract sentence.
2. **"Physics" is not separated from generic semi-supervised learning** (Sec. 4.3, Table 3). The no-physics teacher never sees unlabelled cells in its loss. **Fix:** add one non-physics unlabelled loss, such as prediction consistency under input noise. Otherwise say "a trend constraint on unlabelled cells", and give "two thirds" an interval.
3. **Prior work is overstated and one field is absent** (Abstract sentence 2; Intro para. 4). "Rarely compared" and "usually missing" lack support: the notes class Qin and Choi as records or second-hand, and record a plain-CNN baseline in Xie whose equivalence to the student is unconfirmed. The notes also list four semi-supervised or few-label SOH papers, none cited, although this is the paper's core setting. **Fix:** read these papers, add a semi-supervised SOH paragraph, and until then write "in the few studies we could examine, we did not find…".
4. **Undisclosed change after the plan** (Secs. 3.3, 3.5, Limitations). Git commit `f2e9e10` holds the plan and predates the saved predictions: good evidence. But its teacher used 32 steps four cycles apart, 600 iterations and batch 192; the final code uses 16 steps eight apart, 500 and 128. **Fix:** cite the commit, list the changes, and say why and whether any result had been seen.
5. **Dependence on the labelled draw is underplayed** (Sec. 4.1). TJU's effect is −0.97, −0.21 and −0.22 pp by repeat; HUST's is −0.16, −0.74 and −0.19; MIT changes sign (+0.04 to −0.28). **Fix:** tabulate dataset × repeat, put the run-level interval (−0.43 to −0.14) in the abstract, and preferably add draws.

## Minor Issues
1. **Practical value** (Sec. 4.1). Does 0.27 pp matter? **Fix:** report tail error. From the saved predictions, the 95th-percentile cycle error falls from 7.2 to 5.6 pp (TJU) and 9.2 to 7.7 pp (HUST). Add RMSE and error by SOH range.
2. **Label cost** (Abstract; Sec. 3.4). Calibration uses a further 8–20 labelled cells per fold. **Fix:** state this in Sec. 4.7 and the abstract, or calibrate within the budget.
3. **Teacher under-specified** (Sec. 3.1). **Fix:** add a supplementary table of optimiser, learning rate, iterations, batch, dropout, checkpoint rule and NASA settings (its gap is 20 cycles, not the k = 40 of Sec. 3.2).
4. **Participant flow** (Sec. 3.4). **Fix:** tabulate fit/validation/calibration/test/unlabelled cells per dataset (`split_sizes.csv` has them).
5. **Embedded claim** (Sec. 4.8). The student needs 120 cycles of stored features, scaling and feature extraction; none is counted. Equivalence was tested on random inputs. **Fix:** say so, estimate RAM, and test on real cells.
6. **NASA mechanism** (Sec. 4.6; Abstract). Removing the CNN also cut B0007 error to 5.4 pp, which is unreported, and nominal current worsened Huber. **Fix:** discuss both and write "was associated with" in the abstract.
7. **Relevant papers in the bibliography file go uncited.** Zhang 2025 (Transformer weaker on NASA) supports Sec. 4.3; Zhu 2026 bears on leakage and coverage. **Fix:** cite in Discussion.

## Editorial
- Sec. 4.1: first repeat is −0.27, not −0.28 (table: −0.2748).
- Sec. 4.8: "within 10⁻⁶" should be "about 10⁻⁶" (maximum 1.14 × 10⁻⁶).
- Fig. 2: panels use different x-scales; say so. Fig. 3: add intervals and the self-trained line. Fig. 5 duplicates Table 4; move one to the supplement.
- Fig. 6: legend "without current" should read "nominal current".
- Table 6 overruns the text margin; shorten method names.
- Complete author placeholders; add an environment file with package versions.

## Methodological Assessment
Met: cell-level splits, causal inputs, labelled exploratory analyses. Partly: model specification, participant flow. Not met: external validation, pinned environment.

## Falsification Test
Passed. The plan's rule (interval wholly below zero; under 0.1 pp negligible) is applied; full-label harm is reported prominently. Major issue 4 needs disclosure.

## Discipline-Specific Check (reproducibility)
Code, predictions, tables and data provenance are present. Several scripts were uncommitted at review; push them.

## Cited Evidence Audit
Checked against project notes only, not the sources.

| Citation | Claim | Supported? | Note |
|---|---|---|---|
| Le 2026 | 111 kB; error doubled | Yes | Notes: RMSE +119% |
| Kannan 2026 | 94 kB on microcontroller | Yes | Preprint; say so |
| Xie 2024 | Transformer to CNN | Yes | Has a plain-CNN baseline; mention |
| Qin 2026 | BiRNN to smaller RNN | Partial | Second-hand |
| Choi 2026 | Several teachers, one student | Partial | Second-hand |

## Overall recommendation
Major revision. Issues 1–3 decide whether the conclusion is about deep teachers, physics or unlabelled data.

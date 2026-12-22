---
title: "Adversarial Review: When does a deep teacher help battery health estimation?"
reviewer: peer-reviewer subagent (Reviewer 2)
role: adversarial
date: 2026-12-22
manuscript: paper/manuscript.tex
reporting_standard: TRIPOD+AI (spirit), reproducibility and leakage audit
---

## Summary
The primary scarce-label result survives re-analysis, and I found no train/test leakage. The explanatory claims outrun the evidence, and a post-registration configuration change is undisclosed.

## Major Issues
1. **Undisclosed change to the registered model** (Sec. 3.5 "fixed in a written plan"). Commit f2e9e10 has 32 tokens at stride 4, 600 steps, batch 192, 64 physics pairs. The run used 16, 8, 500, 128, 32 (`common.py:9`). *Fix:* disclose when, why, and whether any result had been seen.

2. **"About two thirds" is fragile and not specifically physics** (abstract, l.134, conclusion). The point share is 62%. My bootstrap gives 44–90% over cells and 32–136% over training runs. By dataset: XJTU 95%, HUST 66%, TJU 65%, MIT −13%. Under run resampling the labelled-only gain is −0.10 (−0.27 to 0.05), so Table 3's interval is optimistic. No non-physics semi-supervised loss was tested, so generic regularisation could explain it. In XJTU and TJU only the monotonic term acts. *Fix:* add a consistency-loss control and a LightGBM with `monotone_constraints`; report the share with a run-level interval.

3. **"Architecture mattered little" is not shown** (l.132, conclusion). Blocks were removed singly, so the rest can compensate; one repeat only. On NASA, without the CNN, B0007 error falls from 17.8 to 5.4 and the mean from 8.84 to 6.10 (`nasa_mae_pp.csv`). Omitted. *Fix:* add an MLP teacher in three repeats, report the NASA ablation, narrow the claim.

4. **NASA cause is overstated** (Sec. 4.6).
   - Supported: B0007's current lies 9.7 training SDs from the mean (clipped at 8), and removing it cuts the error to 0.9 pp.
   - Not supported: that this is a *sensor* offset. A true 1% lower load fits equally.
   - The no-CNN teacher sees the same current yet errs by 5.4.
   - "Identifies the cell" is wrong here: B0007 is held out, so this is extrapolation.
   - Huber *worsens* without current (2.35 to 3.21), contradicting l.222.
   - After the fix, self-training (2.38) equals distillation (2.35); the text cites only direct (2.75).
   
   *Fix:* "current-level shift, consistent with sensor offset"; report all of these.

5. **"Almost constant 17 pp" is false** (l.175, Fig. 6 caption). Error in the five-repeat mean runs from −27 to −9 pp (SD 6.0); repeat means run from 11 to 23. "Within 0.7 pp in inspected runs" has no saved evidence. *Fix:* correct; save training-cell errors.

6. **Whole-life scaling: the leak is not isolated** (Sec. 4.5). It also normalises each cell's features, which alone can help or harm. The XJTU gain vanishes for the MLP (−0.04, −0.22 to 0.10), unreported. *Fix:* add (a) training-scaled features plus life fraction and (b) whole-life-scaled features without cycle index. Drop "nor corrected afterwards".

7. **Label supply is confounded with the unlabelled pool** (Sec. 4.2, Fig. 3). As labels rise from 8 to 32, unlabelled cells fall from about 28 to 4 in XJTU and 42 to 18 in HUST. *Fix:* hold the pool fixed or state the confound. "Harms" also applies only to this recipe: 0.5 mixing with half-data teachers.

8. **The scarce "deep ensemble" is not one** (Sec. 3.6). Its members are the three repeats, each with *different* labelled cells, so it uses up to 24 labels. *Fix:* retrain on one draw, or relabel and drop the comparison.

## Minor Issues
1. **Number mismatches** (all other tabulated values agree):

| Location | Paper | Source |
|---|---|---|
| l.97, repeat 1 | −0.28 | −0.2748, so −0.27 |
| l.97, run interval | −0.43 | −0.4237, so −0.42 |
| l.213, storage | "three or more" | 218/79 = 2.8 for XJTU, TJU |
| l.213, C match | within 10⁻⁶ | up to 1.14×10⁻⁶ |
| l.175, current | 2.009–2.013 A | B0018 is 2.008 A |
| l.149, full-label RUL | 0 to 11 | −0.5 to 10.7; includes zero |

2. **Seed-dependence hidden.** In repeat 1, TJU gained −0.97 while XJTU was 0.00 and MIT +0.04; TJU gained only −0.21 and −0.22 later. Report this, with the run-level interval in the abstract.
3. **Missing RUL fits.** MIT, scarce, fold 1 (code index), repeat 1 has no LightGBM RUL model. Those cells average two repeats, the teacher three.
4. **NASA methods differ from Sec. 3 without notice:** 20-cycle gap, no RUL output, first-three-cycle reference, 150 fixed trees, no early stopping, different student inputs.
5. **Conformal metric mismatched.** The by-cell score targets 90% of cycles per cell, yet the table reports 80%. At 90%, I find 91–92% (by cell) and 68–69% (pooled), distilled. XJTU and HUST use the worst calibration cell as threshold.
6. Flash size omits RAM for the history buffer.
7. The 40-cycle monotonic premise is justified with NASA, but 10% of XJTU 40-cycle pairs rise.

## Editorial
- Cite published dropout, ensemble and Transformer papers.

## Methodological Assessment
Splits, scaling, histories, out-of-fold labels, forward filling (no leading gaps, so no backfill), and paired tests match the text. The bootstrap over cells ignores shared training draws; run resampling treats overlapping folds as independent.

## Falsification Test
Passed. The registered criterion (interval below zero) is met by cell and by run.

## Discipline-Specific Check
Seeds fixed, predictions saved, but most code and all results are uncommitted. `common.py` changed and `train_controls.py` appeared during review; not assessed.

## Cited Evidence Audit
Checked against the project's literature guide, not originals.

| Source | Claim | Verdict |
|---|---|---|
| Le 2026 | 111 kB; error doubled | Supported (RMSE +119%) |
| Kannan 2026 | 94 kB on microcontroller | Supported |
| Qin 2026 | Recurrent network compressed | Consistent; not read in full |
| Acharya 2025 | Neural to tree | Consistent; not read in full |
| Wang 2024 | 387 cells, 16 features | Supported |

## Overall recommendation
Major revision. Keep the primary result; add controls or soften issues 2, 3, 6 and 7.

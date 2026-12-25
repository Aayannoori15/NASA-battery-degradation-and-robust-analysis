# Analysis plan: NASA study of the hybrid model

Written 24 December 2026, before any model was trained on charging curves.
Known beforehand: the earlier study on 387 benchmark cells and on NASA discharge curves (branch `hybrid-distillation-study`), and the data checks described below (window availability, cell lists, correlation of charging time with capacity).

## Question
On unseen NASA cells, does the proposed hybrid (1D-CNN + BiLSTM + Transformer with physics inputs and losses) estimate state of health (SOH) from partial charging curves better than simpler models, and does distilling it improve LightGBM?

## Data
- 15 cells at 24-43 °C: B0005-07, B0018, B0025-34, B0036. Cells tested at 4 °C or at mixed temperatures are excluded because cold lowers measured capacity without ageing.
- Input: the first 3,000 s of charging after 3.8 V, not the full charge. A full charge reveals capacity by counting charge.
- Label: capacity of the discharge that follows, divided by 2 Ah. Labels more than 0.25 Ah from an 11-cycle running median are measurement faults and are dropped everywhere.
- Test conditions given to every model: ambient temperature and discharge current of the capacity test.

## Evaluation
Leave one cell out, 15 folds, 3 seeds. In each fold 3 of the 14 training cells are kept for early stopping.
Primary outcome: mean absolute SOH error per cell, in percentage points (pp).
Primary comparisons, over 15 cells: (1) hybrid minus direct LightGBM; (2) distilled minus direct LightGBM. Supported if the 95% bootstrap interval over cells excludes zero.
The four cells of the previous project (B0005-07, B0018) are also shown alone, beside that project's Huber model.

## Models
Hybrid; LightGBM direct, distilled (0.5 true + 0.5 out-of-fold teacher) and self-trained; ridge on charging time and window charge; training mean; previous project's Huber regression, both as published (discharge features) and refitted on our charging indicators with the same folds.
Ablations: without CNN, BiLSTM, Transformer, physics inputs, physics loss.

## Remaining useful life (exploratory)
Cycles until the 5-cycle median capacity first falls below 1.4 Ah. Known for B0005, B0006, B0018 and B0034 only; B0033 starts below the limit and the rest never reach it. Four cells cannot support a firm claim. Baselines: average training life minus cycles used, and LightGBM.

## Training length
200 steps per network, chosen for computing time (8 networks per fold and seed, two CPU cores) from one 80-step timing run; no held-out result was seen.

## Uncertainty
90% intervals from MC Dropout (30 passes), raw and after conformal calibration on the other cells' held-out errors.

## Changes made after the first run (24 December 2026)
The first run was complete and its results seen when a review of the code found two defects. Both were corrected and every NASA model was retrained once. First-run tables are in `results/nasa/first_run/`.
1. **Faulty labels.** In B0033 nine consecutive aborted discharges (cycles 139-147, 0.2-0.8 Ah beside neighbours of about 1.35 Ah) pulled the 11-cycle running median down and most escaped the filter. For several, the charge accepted in the window exceeded the labelled capacity, which is impossible. The median now spans 25 cycles; the 0.25 Ah limit is unchanged.
2. **RUL training cells.** Early-stopping cells were drawn at random, so the hybrid sometimes trained with few or no RUL labels while the RUL baselines used all of them. RUL now has its own hybrid run in which all other known-life cells are in training. SOH splits are unchanged.

## Third run (written 26 December 2026, before retraining)
A second review, by a colleague, (`docs/review_response.md`) checked commit `2075d29`. All its numerical claims that could be tested were confirmed. The results of the first two runs were known when these decisions were made, so this run is a correction and not an independent confirmation.

**Corrections**
1. The physics loss and the recovery rates pair windows by original cycle number (t and t + 20). Missing end points are skipped. Before, 265 of 1,164 pairs spanned more than 20 cycles.
2. Estimates start at a cell's third usable window, when the reference is complete. One mask covers training targets, validation, pseudo-labels, scoring and calibration. The first two windows serve as history only.
3. The charging-current reference is the median of the first 60 s of charging, and no sample after the 3,000 s cut-off is used.
4. Every usable charge enters the history, also when the capacity measured after it is faulty. The capacity check removes labels only.
5. The capacity-test current is no longer an input, because a vehicle would not have it. This is the primary setting. The hybrid, direct and distilled LightGBM are repeated with it as a laboratory sensitivity analysis.
6. Bootstrap intervals use one stored set of resamples for every model and both end points.

**Unchanged:** cells, SOH splits, seeds, network, loss weights, training length, primary outcome, and the two primary comparisons (hybrid, and distilled, minus direct LightGBM). Intervals for these two are unadjusted. The five ablations are exploratory and also get Bonferroni-adjusted intervals.

**Independent calibration (new, sensitivity).** For each test cell, 9 of the other 14 cells are set aside before fitting; 4 are used for fitting and 1 for early stopping. A cell's score is the 90th percentile of its absolute errors. With 9 calibration cells the 90% split-conformal threshold is the largest score. Intervals from the main run are described as exploratory cross-validation coverage only.

**Benchmark.** Audited, not rerun: no leading value is missing in any of the 387 cells, so backward filling never acted, and inputs and splits are identical after the code clean-up.

Outputs go to a new folder (`results/predictions/run3/`) with data and code hashes and all splits.

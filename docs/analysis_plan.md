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

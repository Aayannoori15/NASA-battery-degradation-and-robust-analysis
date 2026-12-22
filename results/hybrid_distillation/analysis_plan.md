# Analysis plan

Written 22 December 2026, before any teacher or student model was trained.
Known beforehand: the four-cell NASA baselines reported in the literature guide, and descriptive statistics of the 387-cell benchmark.

## Question
Does distilling a physics-guided CNN-BiLSTM-Transformer (teacher) into LightGBM (student) lower state-of-health (SOH) error on unseen cells, compared with training the same LightGBM directly on true labels?

## Data
- Benchmark: 387 cells released with Wang et al. 2024 (XJTU 55, TJU 130, MIT 125, HUST 77); 16 charging features per cycle.
- NASA B0005, B0006, B0007, B0018: raw voltage, current and temperature in the first 600 s of discharge.

## Splits
- Benchmark: 5-fold cross-validation by cell inside each dataset, stratified by batch. Within the non-test cells, 15% of all cells are for interval calibration and are never used to fit.
- Two label settings. Full: all training cells labelled. Scarce: 8 labelled cells (6 fit, 2 validation); remaining training cells have features but no SOH label.
- NASA: leave one cell out.
- Three seeds on the benchmark, five on NASA. A seed also redraws the labelled cells.

## Models
- Teacher: 1D-CNN, BiLSTM, Transformer encoder, over past cycles only.
- Physics terms: penalty on rises in predicted SOH across a 40-cycle gap (short recovery allowed), and RUL must fall by the elapsed cycles.
- Student: LightGBM, one fixed configuration with early stopping. Inputs carry the same history as the teacher.
- Student variants: direct; distilled; self-trained control (pseudo-labels from LightGBM itself, not the teacher).
- Full setting: distilled target = 0.5 true + 0.5 out-of-fold teacher. Scarce setting: true labels on labelled cells, teacher labels with weight 0.5 on unlabelled cells. These weights are fixed, not tuned.

## Primary outcome
Per-cell mean absolute SOH error in percentage points (pp), averaged over seeds, then over cells with equal weight to the four datasets.

Primary comparison: distilled minus direct LightGBM in the scarce setting. Distillation is supported if the 95% bootstrap interval (resampling cells within dataset) lies wholly below zero. A difference smaller than 0.1 pp is called practically negligible.

## Secondary
Full setting; teacher against student; distilled against self-trained; component ablation; 90% interval coverage; RUL on MIT and HUST; NASA; compiled model size.

## Evaluation-leakage check
Compare training-set scaling with whole-life scaling of each test cell (the released benchmark loader) under identical splits and models.

## Added after the first seed was seen (exploratory)
- Label budgets of 16 and 32 cells, to locate where any benefit of distillation ends.
- Error by chemistry in TJU, where the seed-0 benefit was largest.
- After the one-repeat ablation: the no-physics teacher in all three repeats, and a teacher whose physics terms see labelled cells only.
- NASA with measured current replaced by 2 A, after the teacher failed on B0007.
- After peer review: monotone LightGBM, a plain MLP teacher with and without physics terms, and a non-physics consistency loss on unlabelled cells.

## Changes to the setup after this plan was first committed (f2e9e10), before any teacher or student had been scored on test cells
- History: 32 steps four cycles apart became 16 steps eight apart (same span). Training: 600 steps with batch 192 became 500 with batch 128. Physics pairs: 64 became 32 per step. Reason: one timing run (which printed one validation error) showed the original would take too long on two CPU cores.

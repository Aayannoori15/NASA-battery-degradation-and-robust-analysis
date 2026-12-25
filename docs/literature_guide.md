# Literature guide: hybrid deep model and distilled LightGBM for battery SOH and RUL

22 December 2026. Prepared for Aayan Noori, Prahladh Alarpati and Swastik Mukherjee (SRM, Group AD1).

**Main finding.** The proposed teacher (1D-CNN + BiLSTM + Transformer with physics losses) is close to published work, so the architecture is not a safe novelty claim. The less-covered part is the student: whether a deep teacher improves a LightGBM model enough to justify the teacher, tested on unseen cells with calibrated intervals. The data now in the repo cannot support that study.

## 1. Weighted source table

Grade A = must read, B = supporting, C = context. "(not read in full)" means only the abstract, search extract or another paper's description was seen.

| Grade | Author Year | Short title | Access | DOI/Link |
|---|---|---|---|---|
| A | Wang 2024 | pinn-degradation | Open | [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z) |
| A | Zhang 2025 | cnn-sequence-scarcity | Open | [10.1371/journal.pone.0339528](https://doi.org/10.1371/journal.pone.0339528) |
| A | Kannan 2026 | dlnet-edge-distillation | Open preprint | [arXiv 2601.06227](https://doi.org/10.48550/arXiv.2601.06227) |
| A | Le 2026 | charging-indicators-lightgbm | Open | [10.17531/ein/220211](https://doi.org/10.17531/ein/220211) |
| A | Qiu 2026 | transformer-review | Open | [10.1088/3050-287x/aeb31b](https://doi.org/10.1088/3050-287x/aeb31b) |
| A | Wang 2026 | pinn-ltb (not read in full) | Library | [10.1016/j.jechem.2025.08.093](https://doi.org/10.1016/j.jechem.2025.08.093) |
| A | Zhu 2026 | leakage-resistant-rul | Open | [10.3390/batteries12110484](https://doi.org/10.3390/batteries12110484) |
| A | Qin 2026 | duikd-distillation (not read in full) | Library | [10.1016/j.jpowsour.2026.240066](https://doi.org/10.1016/j.jpowsour.2026.240066) |
| B | Severson 2019 | cycle-life-prediction (not read in full) | Library | [10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8) |
| B | Gao 2022 | cnn-bilstm-rul (not read in full) | Check journal | [10.1177/00202940221103622](https://doi.org/10.1177/00202940221103622) |
| B | Tian 2022 | cnn-bilstm-attention (not read in full) | Open | [10.3390/batteries8100155](https://doi.org/10.3390/batteries8100155) |
| B | Basora 2023 | uq-benchmark | Open preprint | [arXiv 2302.04730](https://doi.org/10.48550/arXiv.2302.04730) |
| B | Xie 2024 | cross-modal-distillation (not read in full) | Check journal | [10.1007/s40747-024-01458-4](https://doi.org/10.1007/s40747-024-01458-4) |
| B | Acharya 2025 | gnn-to-tree-distillation (not read in full) | Open | [10.1038/s41598-025-13697-7](https://doi.org/10.1038/s41598-025-13697-7) |
| B | Han 2025 | tcn-transformer-bilstm (not read in full) | Open | [10.3390/coatings15101149](https://doi.org/10.3390/coatings15101149) |
| B | Zeng 2025 | cnn-transformer-lstm (not read in full) | Open | [10.1088/1742-6596/3096/1/012008](https://doi.org/10.1088/1742-6596/3096/1/012008) |
| B | Zhan 2025 | pi-tnet (not read in full) | Library | [10.1016/j.ijepes.2025.111173](https://doi.org/10.1016/j.ijepes.2025.111173) |
| B | Choi 2026 | multi-teacher-distillation (not read in full) | Check journal | [10.1155/er/5535455](https://doi.org/10.1155/er/5535455) |
| B | Ganji 2026 | physics-cnn-transformer (not read in full) | Library | [10.1115/detc2026-193995](https://doi.org/10.1115/detc2026-193995) |
| B | Wei 2026 | cnn-transformer-bigru (not read in full) | Open | [10.3390/batteries12090320](https://doi.org/10.3390/batteries12090320) |
| C | Liao 2024 | dae-bilstm-transformer (not read in full) | Library | [10.1145/3718491.3718650](https://doi.org/10.1145/3718491.3718650) |
| C | Chan 2025 | foundation-model-distillation (not read in full) | Open preprint | [arXiv 2505.08151](https://doi.org/10.48550/arXiv.2505.08151) |
| C | Park 2026 | physics-transformer-indicators (not read in full) | Open | [10.3390/batteries12020048](https://doi.org/10.3390/batteries12020048) |

## 2. What is already published

### Hybrid architectures

The CNN, BiLSTM and Transformer blocks have been combined for batteries in most arrangements, often on the same NASA cells. CNN–BiLSTM appears for RUL in [Gao 2022](https://doi.org/10.1177/00202940221103622) (not read in full) and, with attention, for SOH in [Tian 2022](https://doi.org/10.3390/batteries8100155) (not read in full). Three-block versions include CNN–Transformer–LSTM ([Zeng 2025](https://doi.org/10.1088/1742-6596/3096/1/012008), not read in full), TCN–Transformer–BiLSTM ([Han 2025](https://doi.org/10.3390/coatings15101149), not read in full) and CNN–Transformer–BiGRU ([Wei 2026](https://doi.org/10.3390/batteries12090320), not read in full).

A Transformer is not a clear gain on this little data. In leave-one-battery-out tests on the four NASA cells, [Zhang 2025](https://doi.org/10.1371/journal.pone.0339528) reports RMSE 0.046 for CNN–GRU, 0.047 for CNN–LSTM and 0.065 for CNN–Transformer; a pre-norm Transformer reached 0.054. That study did not test BiLSTM and gave no uncertainty estimates.

### Physics-informed losses

The nearest prior work to the proposal is PINN-LTB, a Transformer–BiLSTM trained with monotonicity, global-slope and empirical physics losses on partial charging data ([Wang 2026](https://doi.org/10.1016/j.jechem.2025.08.093), not read in full). According to [Qiu 2026](https://doi.org/10.1088/3050-287x/aeb31b), the physics terms improved its average and transfer errors but not its maximum error. A physics-informed CNN–Transformer for RUL also exists ([Ganji 2026](https://doi.org/10.1115/detc2026-193995), not read in full), as does a physics-informed Transformer with a monotonicity term ([Zhan 2025](https://doi.org/10.1016/j.ijepes.2025.111173), not read in full).

[Wang 2024](https://doi.org/10.1038/s41467-024-48779-z) is the benchmark to beat. It uses 16 features from a short segment near full charge, a three-term loss (data, degradation equation, monotonicity) and 387 cells split by cell. With one training battery on one XJTU batch, its MAPE was 1.41%, against 3.43% for an MLP and 9.29% for a CNN. The advantage was much smaller, or absent, on some larger datasets.

### Distillation and embedded inference

Distillation for battery health is active, but the students found here are neural networks. Examples are BiGRU to GRU ([Qin 2026](https://doi.org/10.1016/j.jpowsour.2026.240066), not read in full), several deep teachers to a lightweight network ([Choi 2026](https://doi.org/10.1155/er/5535455), not read in full) and a Transformer to a CNN ([Xie 2024](https://doi.org/10.1007/s40747-024-01458-4), not read in full).

The embedded bar is set by [Kannan 2026](https://doi.org/10.48550/arXiv.2601.06227), a preprint. Its student is 94.1 kB, runs in about 21 ms on an Arduino Nano 33 BLE Sense, and has a lower error than its teacher (MAE 0.0066 against 0.0078). Any "embedded BMS" claim now needs a measurement on a real board.

Tree students work in other fields: [Acharya 2025](https://doi.org/10.1038/s41598-025-13697-7) (not read in full) distilled graph networks into tree ensembles, with LightGBM the best student. The searches found no battery paper that distils a deep sequence model into LightGBM. That is a promising gap, not proof that none exists.

### Uncertainty

Uncertainty alone is not new, but calibrated uncertainty is still rare. [Qiu 2026](https://doi.org/10.1088/3050-287x/aeb31b) notes that most battery Transformers give point estimates, and that one model reporting intervals gave no coverage or calibration. [Zhu 2026](https://doi.org/10.3390/batteries12110484) shows the expected reporting: 92.92% coverage for nominal 90% intervals on 21 held-out cells.

MC Dropout and deep ensembles do not guarantee calibration. In a turbofan-engine benchmark, [Basora 2023](https://doi.org/10.48550/arXiv.2302.04730) found both under-confident and no method clearly most accurate. A heteroscedastic network had the best calibration error and was simpler. All methods were overconfident on out-of-distribution units.

### Evaluation

Random splits inflate accuracy. On the four NASA cells, [Le 2026](https://doi.org/10.17531/ein/220211) found RMSE about 119% higher under leave-one-battery-out than under random 5-fold. Its LightGBM reached 4.69% RMSE using constant-voltage indicators and 3.68% after adding constant-current time. The LightGBM model was 111 kB and took 1.4 ms per prediction. This is the direct baseline for the proposed student.

## 3. Checks on the repo data

These were computed from the CSV files in the GitHub repo.

| Proposal needs | What the repo has |
|---|---|
| Raw charging curves, charging dQ/dV, constant-current time | NASA file has discharge cycles only. `Voltage_charge` never exceeds 3.10 V, so it is not a charging curve |
| Dependencies across hundreds of cycles | 132 to 168 cycles per NASA cell |
| RUL labels | At the 1.4 Ah end-of-life limit, B0018, B0006 and B0005 cross at discharge cycles 97, 109 and 125. B0007 never crosses |
| Capacity never "heals" | Measured capacity rises between consecutive cycles in 16.0% to 28.1% of steps, by up to 0.152 Ah |
| A RUL dataset with varied lifetimes | HNEI has 14 cells, but their lifetimes span only 1103 to 1134 cycles |

**HNEI is not a meaningful RUL test.** Predicting "average life of the other cells minus current cycle" gives a mean error of 4.9 cycles over the 14 held-out cells (worst cell 25.5), with no sensor data. A ±30-cycle interval would therefore look excellent on HNEI without showing any skill.

**The 1.14-point headline depends on which cell is held out.** The table shows mean absolute error in SOH percentage points, using the repo's existing 15 features.

| Model | B0005 | B0006 | B0007 | B0018 | Mean of 4 | Random 5-fold |
|---|---|---|---|---|---|---|
| Predict the mean | 8.56 | 11.35 | 7.43 | 7.03 | 8.59 | 8.59 |
| OLS | 3.09 | 3.73 | 2.83 | 1.08 | 2.68 | 0.68 |
| Huber | 1.18 | 4.25 | 2.77 | 1.14 | 2.33 | 0.67 |
| Ridge | 1.77 | 3.86 | 2.39 | 1.31 | 2.33 | 0.80 |
| Voltage slope only | 2.40 | 4.61 | 2.15 | 2.16 | 2.83 | 2.13 |
| LightGBM | 2.80 | 4.07 | 0.77 | 1.50 | 2.28 | 0.50 |

LightGBM and Huber are effectively tied on unseen cells. LightGBM's random-split error is 4.6 times lower than its unseen-cell error. Four cells are too few to rank models reliably. Hyperparameters were fixed, not tuned.

## 4. Assessment of each proposed component

| Component | Verdict | Change to make |
|---|---|---|
| 1D-CNN on V, I, T, dQ/dV | Keep | Obtain charging data; define dQ/dV smoothing in advance |
| BiLSTM | Test, do not assume | Compare with GRU. Use only past cycles, since a bidirectional pass over future cycles leaks the answer |
| Transformer encoder | Test, do not assume | Report the model with and without it |
| Physics inputs | Keep | Constant-current time and resistance growth are well motivated |
| "Never heals" penalty | Change | Penalise rises in the smoothed long-term trend. Capacity recovery after rest is present in the labels |
| MC Dropout or ensemble | Keep, but calibrate | Add conformal calibration on separate cells; report coverage and width |
| Distilled LightGBM | Make this the centre | Compare with the same LightGBM trained directly on true labels |
| "Embedded BMS" | Conditional | Measure flash, RAM and latency on a board, or call it "lightweight" |

## 5. Recommended research question

**Does distilling a physics-informed sequence model into LightGBM improve SOH and RUL prediction on unseen cells, compared with training the same LightGBM directly?**

Working title: *When is a deep teacher worth it? Physics-informed distillation into gradient-boosted trees for battery health on unseen cells.*

The question gives a publishable result either way. If distillation helps, the paper has a new deployment route. If it does not, the paper shows that the cloud model adds cost without benefit.

The teacher needs something extra to teach. If teacher and student see the same few labelled cycles, soft labels may add little. The strongest design lets the teacher label additional cells that have no capacity measurement, which matches a real vehicle fleet.

### Minimum experiments

1. **Data.** Add MATR ([Severson 2019](https://doi.org/10.1038/s41560-019-0356-8), not read in full) and at least one more many-cell set, such as HUST, TJU or XJTU. Keep NASA as a small-data stress test, using the original files that include charging. Drop HNEI for RUL.
2. **Split.** Separate training, calibration and test sets by cell. Fit scaling, feature selection and tuning on training cells only.
3. **Baselines.** Cycle countdown, ridge or Huber, LightGBM on true labels, Wang 2024's PINN, and CNN–GRU.
4. **Ablation.** Remove the CNN, BiLSTM, Transformer and each physics term, one at a time.
5. **Distillation.** Train the student on true labels, teacher labels and a blend. Create teacher labels out-of-fold, so the teacher never labels a cell it trained on.
6. **Uncertainty.** Report 90% interval coverage and width per cell, before and after calibration.
7. **Statistics.** Use at least five seeds and paired comparisons across cells, not across cycles.
8. **Hardware.** Export LightGBM to C and measure it on one microcontroller.

## 6. Reading order

1. Wang 2024, for the physics loss and benchmark.
2. Le 2026, for the LightGBM baseline on the same four cells.
3. Zhang 2025, for the evidence against assuming the Transformer helps.
4. Kannan 2026, for the edge-deployment bar.
5. Wang 2026 (PINN-LTB), the closest overlap; the full text is needed before finalising any novelty claim.
6. Qin 2026, for uncertainty-aware distillation; full text needed.
7. Qiu 2026 and Zhu 2026, for the gaps and the evaluation protocol.

## 7. Open points

- PINN-LTB and Qin 2026 could narrow the claimed gap once read in full.
- The "deep model to LightGBM" gap needs a second search in Scopus or IEEE Xplore.
- The team still has to choose between SOH and RUL as the primary target. SOH is safer: every cycle has a label, while RUL gives one independent endpoint per cell.

## Appendix: search terms

Web and Crossref, 22 December 2026, English only, mostly 2019 onward:

- CNN–BiLSTM–Transformer hybrid, lithium-ion, SOH, RUL, NASA
- Knowledge distillation, LightGBM, gradient boosting, embedded BMS, microcontroller, TinyML
- Physics-informed neural network, monotonic degradation
- Uncertainty quantification, MC Dropout, deep ensemble, conformal, calibration
- Data leakage, cell-level split, cross-battery validation
- Deep teacher to gradient-boosted tree student, cloud–edge

Coverage: IEEE Xplore, Scopus and Web of Science were not searched. Except where marked, papers were read as an automatic summary of their full text, not the text itself, and the summaries of Zhu 2026 and Qiu 2026 stopped before the end of the paper, so check exact numbers before quoting them.

## Update of 26 December 2026
A further web search looked for the two closest papers and for distillation into boosted trees.
- The full texts of Wang 2026 and Qin 2026 were still not available. **Read both before submission.**
- New related work, seen as abstracts only: a dual-stage distillation of liquid neural networks for edge battery prognostics ([Kannan 2026](https://arxiv.org/abs/2601.06227)) and a BiLSTM teacher with a compact student and transfer learning ([Kyrgios 2026](https://sciforum.net/paper/33651), conference abstract).
- No battery study that distils into LightGBM or similar trees was found. Scopus and IEEE Xplore were not searched.

# Distilling deep sequence models into lightweight models for battery SOH/RUL

Read-status tags: **[full text, via summary]** = page fetched, answered by an extraction model, not read line by line. **[record]** = bibliographic record only. **[second-hand]** = taken from the project's `literaturguide.md`, not re-checked. **[title]** = search-result title only.

## Does any battery paper distil a neural teacher into gradient-boosted trees?

### Takeaway
None surfaced in three differently phrased web searches. This is weak evidence of absence: Scopus, IEEE Xplore and Web of Science were not searched, and the two closest Elsevier papers could not be opened.

### Cited Findings
- Kannan 2026 (DLNet, preprint): a liquid neural network is distilled into smaller liquid networks. No tree model is mentioned. **[full text, via summary]** — [arXiv 2601.06227](https://arxiv.org/html/2601.06227v2)
- DLNet's student beat its teacher (MAE 0.0066 vs 0.0078), at about 94 kB and 21 ms on an Arduino Nano 33 BLE Sense. The summary found no undistilled-student result and no statement that test cells were unseen. — [same](https://arxiv.org/html/2601.06227v2)
- Outside batteries, graph networks have been distilled into tree ensembles, with LightGBM the best student (Acharya 2025). **[second-hand]** — [10.1038/s41598-025-13697-7](https://doi.org/10.1038/s41598-025-13697-7)
- LightGBM for battery management on automotive microcontrollers already exists. **[title]** — [Politecnico di Torino](https://iris.polito.it/retrieve/251702a1-b16d-4c87-aaf7-1baea881619c/Enhancing_Intelligent_Battery_Management_on_Automotive_Microcontrollers_Using_LightGBM.pdf)

### Inferences
- Neural-to-tree distillation is not new; only its battery use may be.
- "Embedded LightGBM for batteries" is not a safe novelty claim.

### Gaps
- Not opened: the Torino paper, [arXiv 2505.08151](https://arxiv.org/pdf/2505.08151) (foundation-model distillation), [CityU's integrated distillation framework for SOH](https://scholars.cityu.edu.hk/en/publications/an-integrated-knowledge-distillation-framework-for-battery-soh-es/), and [10.1007/s40747-025-01886-w](https://link.springer.com/10.1007/s40747-025-01886-w) (topic unknown). Check these for tree students.

## What do the four named papers do?

### Takeaway
Only Xie & Zeng could be read. It already tests distillation on held-out cells, but with a CNN student. The other three rest on bibliographic records and second-hand descriptions, so no results are given for them.

### Cited Findings

**Xie & Zeng 2024** **[full text, via summary]** — [10.1007/s40747-024-01458-4](https://link.springer.com/article/10.1007/s40747-024-01458-4)
- Teacher: three-layer Transformer encoder, pre-trained on SOH sequences (window of 3) and then frozen.
- Student: CNN on per-cycle feature matrices; 139,925 parameters for Oxford input. No latency reported.
- Loss: weighted sum of soft (teacher) and hard (true label) terms, both weighted 1/2.
- Data: six NASA cells and eight Oxford cells. Split: leave one cell out.
- Results: Oxford Cell7 RMSE 0.0065, MAE 0.0050. Claimed error reductions are upwards of 25%, some above 94%.
- A plain CNN baseline is included, but the summary could not confirm it is the same network without distillation.
- Data scarcity is claimed as a benefit; the amount of labelled data is not varied against an undistilled student.
- No LightGBM or XGBoost.

**Wang et al. 2026 (PINN-LTB)** **[record]** — [10.1016/j.jechem.2025.08.093](https://doi.org/10.1016/j.jechem.2025.08.093)
- Title: "A generalizable physics-informed neural network for lithium-ion battery SOH estimation utilizing partial charging segments". J. Energy Chem. 112, 977–986.
- Described as a Transformer–BiLSTM with monotonicity, slope and empirical physics losses, which helped average and transfer error but not maximum error. **[second-hand, from Qiu 2026]** — [10.1088/3050-287x/aeb31b](https://doi.org/10.1088/3050-287x/aeb31b)

**Qin et al. 2026 (DUIKD)** **[record, second-hand]** — [10.1016/j.jpowsour.2026.240066](https://doi.org/10.1016/j.jpowsour.2026.240066)
- Title: "Dynamic and uncertainty-aware isomorphic knowledge distillation for state of health estimation of lithium-ion batteries". J. Power Sources 678.
- The guide describes a BiGRU teacher and GRU student. **[second-hand]**

**Choi et al. 2026** **[record, second-hand]** — [10.1155/er/5535455](https://doi.org/10.1155/er/5535455)
- Title: "Multi-Teacher Knowledge Distillation Framework for Lightweight Deep Learning-Based State-of-Health Estimation". Int. J. Energy Research 2026.
- The guide describes several deep teachers and a lightweight network. **[second-hand]**

### Inferences
- On the second-hand description, "LTB" is not LightGBM: PINN-LTB overlaps the planned *teacher*, not the student.
- Physics-informed BiLSTM–Transformer teachers, uncertainty-aware distillation, multi-teacher distillation and leave-one-cell-out distillation should not be claimed as firsts.

### Gaps
- PINN-LTB: publisher page returned empty text. Qin: fetch was rate-limited. Choi: Wiley page failed. For all three, dataset, split and results are unknown.
- Xie & Zeng's Tables 4–6 and 11 were not in the extracted text.

## Which semi-supervised or pseudo-label SOH papers matter?

### Takeaway
SOH estimation with few labels is an established topic, so label scarcity alone is not novel. Candidates were found by title only; none was opened.

### Cited Findings
All **[title]**; no DOI verified:
- "Battery State of health estimation with fewer labelled data: a semi-supervised approach" — [Beijing Institute of Technology](https://pure.bit.edu.cn/en/publications/battery-state-of-health-estimation-with-fewer-labelled-data-a-sem)
- "Semi-supervised battery state of health estimation for field applications" — [DOAJ](https://doaj.org/article/ceefa2fbb14346d583c36fe0ba7970b9)
- Limited labelled field data, semi-supervised regression, SAE paper 2024-01-2200 — [SAE](https://saemobilus.sae.org/articles/tackling-limited-labeled-field-data-challenges-state-health-estimation-lithium-ion-batteries-advanced-semi-supervised-regression-2024-01-2200)
- An auxiliary-label paper (file name only) — [White Rose](https://eprints.whiterose.ac.uk/id/eprint/236908/1/Auxiliary-lable_TII-25-7693.pdf)

### Inferences
- The paper needs a semi-supervised baseline (for example, LightGBM pseudo-labelling itself). Otherwise a gain could come from the extra cells rather than the deep teacher.

### Gaps
- Methods, label fractions, results and any tree learners are unknown. The Crossref search meant to verify DOIs returned HTTP 429.

## What can the journal paper claim?

### Takeaway
Claim the controlled comparison, not the components.

### Inferences
- **Defensible, hedged:** "We found no published battery study that distils a physics-informed sequence model into gradient-boosted trees", with databases and search date stated.
- **Defensible if done:** a same-student test, distilled versus direct, on unseen cells and across labelled-cell counts.
- **Avoid:** "first" for distillation in SOH, CNN–BiLSTM–Transformer hybrids, physics-informed losses, embedded LightGBM or few-label SOH.

### Gaps
- Before submission: full texts of Wang, Qin and Choi, the semi-supervised papers above, and Scopus and IEEE Xplore searches.

# Dataset provenance and evaluation leakage

Read-level tags: [full] full text; [abs] abstract; [meta] Crossref metadata; [page] web page via fetch summary; [code] local clone, commit cc3cc50.
W = [Wang et al. 2024, PubMed/PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11109204/), Nat. Commun. 15:4332, DOI 10.1038/s41467-024-48779-z.

## 1. Dataset provenance

### Takeaway
All four original DOIs resolve in Crossref. Conditions come from W, a secondary source for TJU/MIT/HUST; those originals' full texts were not read.

### Cited Findings
| Set | Cells | Chemistry | Nominal | Temp | Protocol |
|---|---|---|---|---|---|
| XJTU | 55 (LISHEN) | NCM523 | 2.0 Ah | room | 6 batches: fixed, random-current, random-walk, GEO-satellite |
| TJU | 130 = 66 NCA + 55 NCM + 9 NCM/NCA blend | see left | 3.5 / 3.5 / 2.5 Ah | 25, 35, 45 °C (blend: 25 only) | 0.25–4 C |
| MIT | 125 | LFP | 1.1 Ah | 30 °C | one/two-step fast charge, 4 C discharge |
| HUST | 77 (A123 APR18650M1A) | LFP/graphite | 1.1 Ah | 30 °C | same charge, 77 multi-stage discharges |

- Table contents [full] — [W](https://pmc.ncbi.nlm.nih.gov/articles/PMC11109204/)
- XJTU original paper is Wang et al. itself. Article is CC BY 4.0 [meta] — [Crossref](https://api.crossref.org/works/10.1038/s41467-024-48779-z)
- TJU: Zhu et al. 2022, "Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation", Nat. Commun. 13:2261. Abstract confirms 130 cells and three cathodes [abs] — [DOI](https://doi.org/10.1038/s41467-022-29837-w). Data CC BY 4.0, DOI 10.5281/zenodo.6405084 [page] — [Zenodo](https://zenodo.org/record/6405084)
- MIT: Severson et al. 2019, "Data-driven prediction of battery cycle life before capacity degradation", Nat. Energy 4(5):383–391 [meta] — [DOI](https://doi.org/10.1038/s41560-019-0356-8)
- HUST: Ma et al. 2022, "Real-time personalized health status prediction of lithium-ion batteries using deep transfer learning", Energy Environ. Sci. 15(10):4083–4094 [meta] — [DOI](https://doi.org/10.1039/d2ee01676a). Data CC BY 4.0, DOI 10.17632/nsc7hnsg4s.2; page independently confirms 77 cells, 1.1 Ah, 30 °C [page] — [Mendeley](https://data.mendeley.com/datasets/nsc7hnsg4s/2)
- Benchmark size: 387 cells, 310,705 samples [full] — [W](https://pmc.ncbi.nlm.nih.gov/articles/PMC11109204/). Recounted from the CSVs, exact match: HUST 144,366; MIT 85,577; TJU 57,465; XJTU 23,297 [code] — [repo](https://github.com/wang-fujin/PINN4SOH)

### Gaps
- No licence found for MATR (page needs JavaScript) or XJTU data. The PINN4SOH clone has no LICENSE file, so do not state that redistribution is permitted.

## 2. Normalisation, outliers, cycle index

### Takeaway
The paper reports min-max scaling to [−1,1] and a cycle input, but not the scaling scope or the outlier filter. The code does both per cell over its whole recorded life, test cells included.

### Cited Findings
- Inputs are 16 charging features plus time (cycle); features are min-max scaled to [−1,1] [full] — [W](https://pmc.ncbi.nlm.nih.gov/articles/PMC11109204/)
- No statement of scaling scope and no mention of 3-sigma removal in the main text [full; supplement not read] — same source
- Split is by battery, about 6:2:2. Authors argue this avoids train-test leakage, and that end-of-charge features limit protocol leakage (citing Geslin et al.). [full] — same source
- SOH is described once relative to initial capacity, but the equation uses nominal capacity [full] — same source; code divides by nominal [code]
- `dataloader/dataloader.py`, `read_one_csv` [code] — [repo](https://github.com/wang-fujin/PINN4SOH):
  - appends `cycle index` as a feature;
  - drops rows beyond 3 SD in any column, **including the capacity label**, using per-file statistics;
  - scales each file, cycle index included, by its own min and max.
- Our recount: this filter drops 6,602 of 310,705 rows (2.1%): MIT 3,715, HUST 1,194, XJTU 1,006, TJU 687 [code].
- Third-party audit of PINN4SOH (82 test cells): untuned gradient boosting beats the PINN in 10 of 11 experiments; errors 0.79% vs 0.93% with authors' preprocessing, 0.66% vs 0.73% with "deployable" preprocessing. README does not define the difference or name min-max scaling. Unreviewed; Zenodo DOI 10.5281/zenodo.23760837 (not checked) [page] — [soh-proxy-leakage](https://github.com/esreferdoganhub/soh-proxy-leakage)

### Inferences
- The scaled cycle index equals the fraction of recorded life (−1 first retained cycle, +1 last). It therefore encodes the test cell's final cycle, unknown in deployment. This is future-information leakage even with cell-level splits. Feature extrema leak similarly.
- Filtering on the test label can remove hard points from scoring.
- Direction of effect is not established: the audit's errors were *lower* with its deployable preprocessing. Test by ablation; do not assert inflation.

### Gaps
- No peer-reviewed criticism of whole-life per-battery normalisation in this benchmark was found. GitHub issues could not be read, so their content is unknown.

## 3. Leakage literature

### Takeaway
Cite Kapoor & Narayanan for ML generally and Geslin et al. for batteries.

### Cited Findings
- Kapoor & Narayanan 2023, "Leakage and the reproducibility crisis in machine-learning-based science", Patterns 4(9):100804 [meta] — [DOI](https://doi.org/10.1016/j.patter.2023.100804)
- Geslin et al. 2023, "Selecting the appropriate features in battery lifetime predictions", Joule 7(9):1956–1965 [meta] — [DOI](https://doi.org/10.1016/j.joule.2023.07.021). Preprint abstract: on Severson data, features that encode cycling conditions raise accuracy by capturing protocol differences, and transfer worse to identically cycled cells [abs] — [ChemRxiv](https://doi.org/10.26434/chemrxiv-2023-0zhhd)
- Zhu, Wang, Chen, Sun, Jiang 2026, Batteries 12(11):484, DOI 10.3390/batteries12110484: treats cells as the independent unit, uses causal features, and excludes future observations and the test-cell endpoint. RUL, on NASA, CALCE, HUST, MATR [page, first 100k of 181k characters] — [MDPI](https://www.mdpi.com/2313-0105/12/11/484)

### Gaps
- Kapoor & Narayanan's body was not read here.

## 4. NASA PCoE citation

### Cited Findings
- B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA [page] — [NASA](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)
- The repository asks users to acknowledge it and the donors; no licence is listed for this entry [page] — same source

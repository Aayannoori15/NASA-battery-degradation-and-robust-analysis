# Methods references and target-journal requirements

Read codes: **[A]** metadata + abstract read; **[M]** metadata record only; **[W]** web page read through a summarising fetch tool; **[U]** unverified, from memory. No paper was read in full.

## 1. Methods references

### Takeaway
All ten references exist, with title and authors confirmed. NeurIPS/ICML page numbers, and some venues, are from memory and need a check before submission.

### Cited Findings
- **LightGBM** [A]: Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T-Y. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NIPS 30, 2017. — [NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). Pages 3146–3154 [U].
- **Distillation** [A]: Hinton G, Vinyals O, Dean J. Distilling the Knowledge in a Neural Network. 2015, arXiv:1503.02531. — [arXiv](https://arxiv.org/abs/1503.02531).
- **Model compression** [M]: Buciluǎ C, Caruana R, Niculescu-Mizil A. Model compression. Proc. 12th ACM SIGKDD, 2006, 535–541 — [DOI](https://doi.org/10.1145/1150402.1150464).
- **MC Dropout** [A]: Gal Y, Ghahramani Z. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. arXiv:1506.02142 (2015) — [arXiv](https://arxiv.org/abs/1506.02142). ICML 2016, PMLR 48:1050–1059 [U].
- **Deep ensembles** [A]: Lakshminarayanan B, Pritzel A, Blundell C. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. arXiv:1612.01474 (2016) — [arXiv](https://arxiv.org/abs/1612.01474). NIPS 30, 2017, 6402–6413 [U].
- **Conformal tutorial** [M]: Angelopoulos AN, Bates S. Conformal Prediction: A Gentle Introduction. Found. Trends Mach. Learn. 2023;16(4):494–591 — [DOI](https://doi.org/10.1561/2200000101).
- **Grouped conformal 1** [A]: Dunn R, Wasserman L, Ramdas A. Distribution-Free Prediction Sets for Two-Layer Hierarchical Models. JASA 2023;118(544):2491–2502 (online 2022) — [DOI](https://doi.org/10.1080/01621459.2022.2060112). Exchangeability fails when observations are clustered by subject; proposes CDF pooling (asymptotic coverage) and subsampling variants — [arXiv:1809.07441](https://arxiv.org/abs/1809.07441).
- **Grouped conformal 2** [A]: Lee Y, Barber RF, Willett R. Distribution-free inference with hierarchical data. arXiv:2306.06342 (2023). Derives a hierarchical exchangeability notion that extends conformal prediction and jackknife+ to repeated measurements — [arXiv](https://arxiv.org/abs/2306.06342).
- **Transformer** [A]: Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, Kaiser Ł, Polosukhin I. Attention Is All You Need. 2017, arXiv:1706.03762 — [arXiv](https://arxiv.org/abs/1706.03762). NIPS 30, 5998–6008 [U].
- **LSTM** [M]: Hochreiter S, Schmidhuber J. Long Short-Term Memory. Neural Comput. 1997;9(8):1735–1780 — [DOI](https://doi.org/10.1162/neco.1997.9.8.1735).
- **Trees vs deep learning** [A]: Grinsztajn L, Oyallon E, Varoquaux G. Why do tree-based models still outperform deep learning on tabular data? 2022, arXiv:2207.08815. Across 45 datasets, trees stay state of the art at about 10K samples — [arXiv](https://arxiv.org/abs/2207.08815). NeurIPS 35 Datasets & Benchmarks, 507–520 [U].

### Inferences
- Cycles within a cell are repeated measurements, so calibrate by cell. Pooling cycles as if exchangeable does not support a coverage guarantee for a new cell.
- With few calibration cells, a cell-level guarantee gives wide or even infinite intervals. Report the number of calibration cells.

### Gaps
- Pages marked [U]: PMLR and DBLP were unreachable from the shell.
- No arXiv journal reference is recorded for Lee et al.; a later journal version was not searched for.

## 2. Capacity regeneration after rest

### Takeaway
Two Journal of Energy Storage papers address this directly by title. Neither abstract was available, so read them before attributing a mechanism or magnitude.

### Cited Findings
- [M] Epding B, Rumberg B, Jahnke H, Stradtmann I, Kwade A. Investigation of significant capacity recovery effects due to long rest periods during high current cyclic aging tests in automotive lithium ion cells and their influence on lifetime. J. Energy Storage 2019;22:249–256 — [DOI](https://doi.org/10.1016/j.est.2019.02.015).
- [M] Fath JP, Alsheimer L, Storch M, Stadler J, Bandlow J, Hahn S, Riedel R, Wetzel T. The influence of the anode overhang effect on the capacity of lithium-ion cells – a 0D-modeling approach. J. Energy Storage 2020;29:101344 — [DOI](https://doi.org/10.1016/j.est.2020.101344).

### Inferences
- A hard monotonic penalty conflicts with real rest-related recovery. Use a soft penalty, or exempt cycles after rests, and do not call every capacity rise unphysical.

### Gaps
- Mechanism and effect size not verified.

## 3. Journals

### Takeaway
Shortlist: **Journal of Energy Storage** and **Energy and AI**. Only the second's requirements could be verified.

### Cited Findings
**Energy and AI** [W; stored copies dated 2026-10-03]
- Scope: work joining energy and AI; papers covering only one side are unsuitable. No word or page limit found. Highlights: 3–5 bullets, 85 characters each. Abstract: 250 words. Keywords: 1–7. Graphical abstract optional. Numbered references — [Guide](https://www.sciencedirect.com/journal/energy-and-ai/publish/guide-for-authors).
- Fully open access; USD 4,270 before tax, adjustable by author country and institution — [OA options](https://www.sciencedirect.com/journal/energy-and-ai/publish/open-access-options).

**Elsevier AI policy** [W; covers Elsevier journals, so also Journal of Energy Storage]
- Authors declare the tool, purpose and oversight in a separate statement at submission. Basic spelling and grammar checks are exempt. AI cannot be an author.
- AI used in the research itself, including writing code or analysing data, belongs in Methods with name, version and developer — [Policy](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals).

### Inferences
- Journal of Energy Storage is ranked first on topic, from its battery-ageing papers above; its scope page was not read.
- Energy and AI fits the distillation angle, but its fee applies to every article. Get the personalised quote first.
- This project uses Claude for code and drafting, so both a Methods disclosure and the declaration look necessary.

### Gaps
- **Journal of Energy Storage**: official pages failed three times. Scope, length, abstract and highlights limits, and fees are unverified. Memory suggests hybrid (no fee by the subscription route) [U]. Check the guide in a browser.
- Journal of Power Sources and Reliability Engineering & System Safety guides also failed to load. Applied Energy and Batteries were not checked, so the ranking is not a full comparison.

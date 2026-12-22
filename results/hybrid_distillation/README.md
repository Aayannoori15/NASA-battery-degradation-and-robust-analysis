# Hybrid teacher and distilled LightGBM for battery SOH

**Question.** Does distilling a physics-guided CNN-BiLSTM-Transformer into LightGBM beat training the same LightGBM directly, on unseen cells?

**Answer.** Yes with few labelled cells, no with many.

| Labelled cells per dataset | Direct LightGBM | Distilled LightGBM |
|---|---|---|
| 8 | 1.83 | **1.55** |
| 16 | 1.32 | **1.14** |
| 32 | 0.98 | 0.94 |
| All | **0.78** | 0.90 |

Mean absolute SOH error in percentage points, 387 cells, cell-level cross-validation. The gain comes from letting the teacher learn from unlabelled cells. A generic loss or a plain perceptron achieves most of it, so neither the hybrid architecture nor the physics terms are essential.

## Contents
- `paper/manuscript.pdf`, `.tex`, `references.bib`, `figures/`: journal draft
- `analysis_plan.md`: plan written before training, with every later addition and change marked
- `tables/`: every number in the paper
- `predictions/`: per-cell errors for every model. Cycle-level benchmark predictions are not published because they contain the benchmark's measured capacities; the training scripts recreate them
- `embedded/`: distilled students as C code (size measured; not run on a board)
- `reviews/`: two AI reviews of the first draft and the response
- `literature/`: literature guide and notes

## Reproduce
About five hours on two CPU cores.
```bash
cd results/hybrid_distillation/code
pip install -r requirements.txt
git clone https://github.com/wang-fujin/PINN4SOH external/PINN4SOH && git -C external/PINN4SOH checkout cc3cc50
for d in XJTU TJU MIT HUST; do
  for s in 0 1 2; do python train_benchmark.py $d $s; done
  python train_benchmark.py $d 0 no_cnn no_bilstm no_transformer no_physics cnn_gru
  python train_budget.py $d; python train_physics.py $d; python train_controls.py $d
done
python train_nasa.py; python train_nasa.py nocurrent; python nasa_training_fit.py; python leakage_check.py
python analyse.py; python figures.py
python export_c.py   # also needs gcc, ziglang and pyelftools
```
The benchmark data are not copied here because their repository states no licence.

## Before submission
- Read in full the papers marked "not read in full" in `literature/`, above all PINN-LTB (Wang 2026), Qin 2026 and Choi 2026.
- Search Scopus and IEEE Xplore for earlier neural-to-tree distillation on batteries.
- Check the code, numbers and references yourselves; complete the author, funding and AI-use statements.

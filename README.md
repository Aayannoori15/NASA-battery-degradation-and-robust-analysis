# Hybrid battery health model: cloud network and embedded LightGBM

A physics-informed **CNN–BiLSTM–Transformer** estimates battery state of health (SOH) and remaining useful life (RUL) from partial charging curves. A **LightGBM** model distilled from it is exported as C code for a battery management system.

Group AD1, SRM Institute of Science and Technology: Aayan Noori, Prahladh Alarpati, Swastik Mukherjee.

## Model
| Part | Role | Code |
|---|---|---|
| 1D-CNN | Reads V, I, T and dQ/dV charging curves of each cycle | `src/hybrid.py` |
| BiLSTM | Follows recent cycle-to-cycle change | `src/hybrid.py` |
| Transformer | Relates cycles across a 32-cycle history | `src/hybrid.py` |
| Physics | Resistance growth, charging time, thermal stress as inputs; loss against rising SOH trends | `src/nasa.py`, `src/hybrid.py` |
| Uncertainty | MC Dropout and conformal calibration for SOH and RUL | `experiments/analyse_nasa.py` |
| Embedded model | Distilled LightGBM, C code, 79 kB flash on Cortex-M4F (size only; not run on a board) | `src/student.py`, `models/student_embedded.c` |

## Results on unseen cells
Mean absolute SOH error in percentage points.

| Model | 4 standard NASA cells | All 15 NASA cells | 387 cells, 8 labelled per dataset | 387 cells, all labelled |
|---|---|---|---|---|
| Hybrid | **2.13** | 3.24 | **1.54** | **0.78** |
| LightGBM, distilled | 3.01 | 3.25 | 1.55 | 0.90 |
| LightGBM, direct | 2.58 | **2.62** | 1.83 | **0.78** |
| Previous project (Huber) | 2.33 | – | – | – |

- The hybrid and distillation help when few cells have capacity labels. With every cell labelled, LightGBM trained directly is as good or better.
- On NASA the hybrid fails on B0033 (13 pp), one of two cells aged for long at 4 A.
- NASA RUL is known for only four cells: hybrid error 20 cycles, LightGBM 12. ±30 cycles held for 81% of cycles.
- MC Dropout alone is overconfident: its 90% intervals covered 45% (SOH) and 38% (RUL) of cycles.

## Layout
- `src/` model, features, student, C export
- `experiments/` training, tables, figures; `experiments/benchmark/` the 387-cell study
- `data/` processed NASA charging windows; `models/` trained models; `results/` predictions and tables
- `paper/` manuscript (PDF, Word, LaTeX); `docs/` analysis plan and literature guide
- `previous_project/` our earlier robust-regression model, kept for comparison only

## Reproduce
```bash
pip install -r requirements.txt
python previous_project/evaluate.py
rm results/predictions/nasa_*.csv            # finished cells are skipped, so clear them to retrain
python experiments/run_nasa.py 0 2 & python experiments/run_nasa.py 1 2; wait   # about 55 min on two CPU cores
python experiments/analyse_nasa.py && python experiments/figures.py
python experiments/train_final.py            # released models and C code; needs gcc
```
`data/nasa_charge_windows.npz` is included. To rebuild it, clone https://github.com/iamShreerang/Battery-Analysis-using-NASA-Battery-Dataset and call `nasa.build("<clone>/cleaned_dataset")`.

Benchmark (about five hours):
```bash
git clone https://github.com/wang-fujin/PINN4SOH external/PINN4SOH && git -C external/PINN4SOH checkout cc3cc50
cd experiments/benchmark
for d in XJTU TJU MIT HUST; do
  for s in 0 1 2; do python train_benchmark.py $d $s; done
  python train_benchmark.py $d 0 no_cnn no_bilstm no_transformer no_physics cnn_gru
  python train_budget.py $d; python train_physics.py $d; python train_controls.py $d
done
python analyse.py
```
The benchmark data are not copied here because their repository states no licence.

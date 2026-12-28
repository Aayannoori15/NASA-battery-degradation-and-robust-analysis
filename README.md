# When does distillation improve battery health estimation?

A physics-informed **CNN–BiLSTM–Transformer** estimates battery state of health (SOH) and remaining useful life (RUL) from partial charging curves. A small **LightGBM** model is distilled from it and exported as C code. This repository tests when that helps, on cells the models have never seen.

Group AD1, SRM Institute of Science and Technology: Aayan Noori, Prahladh Alarpati, Swastik Mukherjee.
Paper: [`paper/manuscript.pdf`](paper/manuscript.pdf) (also Word and LaTeX). Changes: [`CHANGELOG.md`](CHANGELOG.md).

## Results
Mean absolute SOH error on unseen cells, in percentage points (pp).

| Model | 4 standard NASA cells | All 15 NASA cells | 387 cells, 8 labelled per dataset | 387 cells, all labelled |
|---|---|---|---|---|
| Hybrid | 2.31 | 2.85 | **1.54** | **0.78** |
| LightGBM, distilled | 3.45 | 3.04 | 1.55 | 0.90 |
| LightGBM, direct | 2.70 | **2.53** | 1.83 | **0.78** |
| Previous project (Huber, discharge data) | 2.33 | – | – | – |

- **Few labels:** with eight labelled cells per dataset, distillation cuts LightGBM's error by about 15%. Shown on prepared features, not yet on raw charging curves.
- **All cells labelled:** distillation did not help. On NASA the error rose by 0.51 pp (95% interval 0.06 to 0.98; −0.004 to 1.06 when allowing for two comparisons).
- **Hybrid against direct LightGBM on NASA:** +0.32 pp, interval −0.21 to 0.93, so the data do not show which is better.
- **Parts of the hybrid:** none had a clear effect on NASA.
- **RUL:** on five NASA cells, LightGBM 13.3 cycles, hybrid 16.1, countdown 16.3 (exploratory). On the benchmark with few labels the hybrid is better by 28 cycles, all of it from the HUST cells.
- **Uncertainty:** "90%" dropout ranges covered 39% of cycles. Ranges calibrated on separate cells covered 98% but were 27.5 pp wide.

The NASA study was run three times; [`docs/analysis_plan.md`](docs/analysis_plan.md) records why. Nothing has been run on a microcontroller.

## Layout
| Folder | Content |
|---|---|
| `src/` | Charging windows and indicators, hybrid, LightGBM, C export, inference |
| `experiments/` | Training, tables, figures; `benchmark/` holds the 387-cell study |
| `examples/` | One-cell example with expected output |
| `tests/` | Checks on cycle gaps, look-ahead, held-out cells, C export, saved tables and paper numbers |
| `data/`, `models/`, `results/` | Processed NASA windows, released models, predictions, splits and tables |
| `paper/`, `docs/` | Manuscript; analysis plan, data sources, literature guide, responses to reviews |
| `previous_project/` | Earlier robust-regression model, for comparison only |

## Use the models on one cell
```
python examples/predict_one_cell.py
```
Input: time-ordered charges with `cycle, time_s, voltage_v, current_a (charging positive), temperature_c`, and the ambient temperature in °C. At least three usable charges are needed, each with 3,000 s of data after the cell passes 3.8 V. A charge without a full window is skipped with a warning. Malformed input raises an error: missing columns or values, time running backwards, cycle numbers that are not increasing whole numbers, or fewer than three usable charges. The inputs of the C function `soh_predict` are listed in order in `models/student_inputs.txt`.

## Reproduce
Python 3.13; the commands work on Linux, macOS and Windows. The C export also needs gcc.
```
python -m pip install -r requirements.txt
python -m pytest tests
python experiments/analyse_nasa.py
python experiments/benchmark/paired_rul.py
python experiments/figures.py
```
To retrain the NASA study (about 2.5 hours on one CPU core), set a new `RUN` name in `src/nasa.py`, then:
```
python experiments/run_nasa.py 0 1
python experiments/analyse_nasa.py
python experiments/train_final.py
python experiments/figures.py
```
Analysis and figures read the same `RUN`. They stop if a cell is missing, if data or training code differ from the run's records, or if the tables come from other predictions. Each figure stores its run (`paper/figures/sources.json`).
`run_nasa.py 0 2` and `run_nasa.py 1 2` in two terminals share the work. Small numerical differences between machines are normal. `data/nasa_charge_windows.npz` is included; to rebuild it, see [`docs/data_sources.md`](docs/data_sources.md) and call `nasa.build("<clone>/cleaned_dataset")`.

Benchmark (about five hours). First set a new `RUN` name in `experiments/benchmark/errors.py`; the released run is closed. Then run the training lines for each dataset `XJTU`, `TJU`, `MIT`, `HUST`, and the first one for seeds 0, 1 and 2:
```
git clone https://github.com/wang-fujin/PINN4SOH external/PINN4SOH
git -C external/PINN4SOH checkout cc3cc50
cd experiments/benchmark
python train_benchmark.py XJTU 0
python train_benchmark.py XJTU 0 no_cnn no_bilstm no_transformer no_physics cnn_gru
python train_budget.py XJTU
python train_physics.py XJTU
python train_controls.py XJTU
python analyse.py
cd ../..
python experiments/figures.py
```
`analyse.py` also writes the error of every cell, fold, seed and model, and builds the paired RUL tables from that new file. An error file that does not match the run or its predictions is refused.

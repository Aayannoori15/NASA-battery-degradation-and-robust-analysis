# Response to the review of commit `5fecfb1`

Review received 28 December 2026. Every point was checked against the code and found correct. No model was retrained, and no published number changed.

| Point | Action |
|---|---|
| Teacher exposure (2.3) | Corrected. Full labels: the hybrid estimates only cells whose labels it was not trained on. Few labels: it first learns from the unlabelled training cells through the penalties. Appendix A.5 adds that these cells also help to scale the inputs. Test cells are never used. |
| Input description (2.1 to 2.3) | Corrected. Resistance, starting voltage and the reference current come from the start of charging; accumulated heat stress uses earlier windows. LightGBM's other inputs are named. |
| How RUL was trained (A.4) | Rewritten: four cells supply RUL labels; the hybrid also learns SOH from seven more, with three for choosing the training step. |
| Rises in SOH (3.3) | Defined as more than 0.5 pp over 20 cycles and no longer called errors. |
| Released models (A.9) | The paper says their own accuracy has not been measured. |
| Figures tied to `run3` | `experiments/nasa_run.py` loads the run named in `src/nasa.py` for both analysis and figures. It needs all 15 cells and checks data hash, training-code hash, cells and seeds. `results/nasa/run.json` records the run; figures refuse tables from other predictions and store the run in each PNG and in `sources.json`. |
| Stale paired benchmark results | `analyse.py` now writes the error of each dataset, setting, fold, seed, cell and model, keeps missing values, and passes that file to `paired_rul.py`. The run name is in `experiments/benchmark/errors.py`. Files from another run, or older than the predictions beside them, are refused. A finished run cannot be overwritten. |
| Tests | A copied run with shifted predictions changes Figures 2 and 4 and is labelled with its own name. Changing one paired result moves the contrast; restoring it returns 508 pairs and -27.99 cycles. The current figures are pixel-identical to the previous ones. |

The training-code hash of the NASA run covers `src/nasa.py`, `src/hybrid.py`, `src/student.py` and `experiments/run_nasa.py`. None of these changed. The benchmark's cycle-level predictions are not in the repository (no stated licence for the data), so the record of `run1` covers the error file only.

## Still open for the authors
Contributions, funding, competing interests and approval of the AI statement; the NASA data terms; reading Wang 2026 and Qin 2026 in full; a Scopus and IEEE Xplore search; merging into `main`; a tagged release that the paper can cite.

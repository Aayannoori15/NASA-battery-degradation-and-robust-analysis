# Data sources and terms

| Data | Source and version | Terms found | What this repository contains |
|---|---|---|---|
| NASA battery ageing set (Saha and Goebel, 2007) | https://github.com/iamShreerang/Battery-Analysis-using-NASA-Battery-Dataset at `d496fa5`, folder `cleaned_dataset`; four cells checked against the original files in https://github.com/soorajsrajan97/battery-aging-analysis | The copy states no licence. The original is published by the NASA Prognostics Center of Excellence; its data page asks users to cite the source. Confirm the current terms there before republishing. | Processed charging windows of 15 cells (`data/nasa_charge_windows.npz`) and six raw charges of B0005 (`examples/`) |
| Benchmark features, 387 cells (Wang et al., 2024) | https://github.com/wang-fujin/PINN4SOH at `cc3cc50` | The repository states no licence | No cycle-level data; result tables and one error per cell only |

The hash of the NASA file used for every result is stored in `results/predictions/run3/*.json`.

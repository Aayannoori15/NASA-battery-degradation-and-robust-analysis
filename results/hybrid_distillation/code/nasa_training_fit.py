"""How well does the NASA teacher fit its own training cells, and how variable is its error on the held-out cell? python nasa_training_fit.py"""
import os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); ns = {"__file__": os.path.join(H, "train_nasa.py")}
exec(open(ns["__file__"]).read().split("rows = []; t0")[0], ns); cells, r = ns["cells"], []
for te in cells:
    tr = [b for b in cells if b != te]
    for seed in range(5):
        T = ns["train"](tr, seed); e = 100 * (T(te) - cells[te]["y"])
        r.append(dict(held_out=te, seed=seed, train_mae=np.mean([100 * np.abs(T(b) - cells[b]["y"]).mean() for b in tr]), train_mae_worst_cell=max(100 * np.abs(T(b) - cells[b]["y"]).mean() for b in tr), test_bias=e.mean(), test_error_sd=e.std()))
d = pd.DataFrame(r); d.to_csv(os.path.join(H, "..", "tables", "nasa_training_fit.csv"), index=False, float_format="%.3f"); print(d.groupby("held_out").mean().round(2)); print(d.train_mae_worst_cell.max())
i = {b: np.array([c.mean() for c in cells[b]["c"][:, 1]]) for b in cells}; print({b: (round(v.mean(), 4), round(v.std(), 4)) for b, v in i.items()})

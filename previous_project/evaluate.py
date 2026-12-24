"""The previous project's Huber model, tested on each of its four cells in turn. python previous_project/evaluate.py"""
import os
import numpy as np, pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
H = os.path.dirname(os.path.abspath(__file__)); d = pd.read_csv(f"{H}/cycle_features.csv"); X = [c for c in d if c not in ("Battery", "cycle", "capacity_ah", "soh")]; rows = []
for b in sorted(d.Battery.unique()):
    a, t = d[d.Battery != b], d[d.Battery == b]; p = make_pipeline(StandardScaler(), HuberRegressor(alpha=1e-4, max_iter=5000)).fit(a[X], a.soh).predict(t[X])
    rows.append(pd.DataFrame(dict(cell=b, cycle=t.cycle, soh=t.soh, pred=p)))
r = pd.concat(rows); r.to_csv(f"{H}/../results/nasa/previous_huber_predictions.csv", index=False, float_format="%.6g"); print(len(X), "features", (100 * (r.pred - r.soh).abs()).groupby(r.cell).mean().round(2).to_dict())

"""The embedded model: LightGBM on health indicators only, trained directly or on the hybrid's outputs."""
import numpy as np, lightgbm as lgb
from nasa import HI, REF

PARAMS = dict(objective="l2", learning_rate=0.05, num_leaves=15, min_child_samples=20, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, num_threads=1, verbose=-1, deterministic=True)
NAMES = HI + [n + "_change" for n in HI] + [n + "_mean10" for n in HI] + ["ambient_scaled", "cycle"]      # ambient_scaled = (deg C - 24) / 20


def inputs(d):
    """One row per window: indicators, change from the first three windows, mean of the last ten, conditions, cycle."""
    h, n = d["hi"], len(d["hi"]); trail = np.stack([h[max(0, k - 9):k + 1].mean(0) for k in range(n)])
    return np.concatenate([h, h - h[:REF].mean(0), trail, np.tile(d["cond"], (n, 1)), d["cycle"][:, None]], 1)


def stack(D, cells, target=None, key="soh"):
    """Rows with a finite target; each cell has the same total weight."""
    X, y, w = [], [], []
    for b in cells:
        t = np.asarray((target or {}).get(b, D[b][key]), float); k = np.isfinite(t) & D[b]["elig"]; X.append(inputs(D[b])[k]); y.append(t[k]); w.append(np.full(k.sum(), 100 / max(k.sum(), 1)))
    return np.concatenate(X), np.concatenate(y), np.concatenate(w)


def fit(D, tr, va, seed=0, target=None, trees=300):
    """target: {cell: values} to use instead of the measured SOH."""
    assert not set(tr) & set(va); X, y, w = stack(D, tr, target); Xv, yv, wv = stack(D, va)
    return lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(X, y, weight=w), trees, valid_sets=[lgb.Dataset(Xv, yv, weight=wv)], callbacks=[lgb.early_stopping(40, verbose=False)])

"""The embedded model: LightGBM on health indicators only, trained directly or on the hybrid's outputs."""
import numpy as np, lightgbm as lgb

PARAMS = dict(objective="l2", learning_rate=0.05, num_leaves=15, min_child_samples=20, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, num_threads=1, verbose=-1, deterministic=True)


def inputs(d):
    h, n = d["hi"], len(d["hi"]); trail = np.stack([h[max(0, k - 9):k + 1].mean(0) for k in range(n)])
    return np.concatenate([h, h - h[:3].mean(0), trail, np.tile(d["cond"], (n, 1)), d["cycle"][:, None]], 1)


def fit(D, tr, va, seed=0, target=None, trees=300):
    """target: {cell: values} to use instead of the measured SOH. Cells carry equal weight."""
    X, y, w = np.concatenate([inputs(D[b]) for b in tr]), np.concatenate([(target or {}).get(b, D[b]["soh"]) for b in tr]), np.concatenate([np.full(len(D[b]["soh"]), 100 / len(D[b]["soh"])) for b in tr])
    Xv, yv, wv = np.concatenate([inputs(D[b]) for b in va]), np.concatenate([D[b]["soh"] for b in va]), np.concatenate([np.full(len(D[b]["soh"]), 100 / len(D[b]["soh"])) for b in va])
    return lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(X, y, weight=w), trees, valid_sets=[lgb.Dataset(Xv, yv, weight=wv)], callbacks=[lgb.early_stopping(40, verbose=False)])

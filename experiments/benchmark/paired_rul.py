"""Benchmark RUL tables from the released errors (one per cell, fold and seed). python experiments/benchmark/paired_rul.py [OUTPUT_FOLDER]
Two models are compared only where both have a result for the same cell, fold and seed. Differences are averaged within a cell,
then over cells, then over MIT and HUST. The bootstrap resamples cells within each dataset (10,000 draws, seed 7)."""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "benchmark"); KEY = ["setting", "ds", "fold", "seed", "cell"]
PAIRS = [("teacher", "lgb_direct"), ("lgb_distilled", "lgb_direct"), ("lgb_selftrain", "lgb_direct"), ("lgb_distilled", "lgb_selftrain"), ("teacher", "countdown"), ("lgb_direct", "countdown")]


def matched(E, a, b, col="rul_ae"):
    """Rows of E (long format) where models a and b both have a value."""
    return E[E.model.isin([a, b])].pivot(index=KEY, columns="model", values=col).reindex(columns=[a, b]).dropna()


def compare(E, setting, a, b, dsets=("MIT", "HUST"), nb=10000, seed=7):
    w = matched(E[E.setting == setting], a, b); d = (w[a] - w[b]).groupby(["ds", "cell"]).mean(); lv = w.groupby(["ds", "cell"]).mean().groupby("ds").mean(); rng = np.random.default_rng(seed); r = []
    B = {x: (lambda v: v[rng.integers(0, len(v), (nb, len(v)))].mean(1))(d[x].to_numpy()) for x in dsets}
    for scope in ("All", *dsets):
        k = list(dsets) if scope == "All" else [scope]; lo, hi = np.percentile(np.mean([B[x] for x in k], 0), [2.5, 97.5])
        r.append(dict(setting=setting, comparison=f"{a} - {b}", scope=scope, pairs=int(w.index.get_level_values("ds").isin(k).sum()), cells=int(sum(len(d[x]) for x in k)), mean_a=lv.loc[k, a].mean(), mean_b=lv.loc[k, b].mean(), diff=np.mean([d[x].mean() for x in k]), lo=lo, hi=hi))
    return r


def main(out):
    E = pd.read_csv(f"{R}/predictions/per_cell_errors.csv.gz"); E = E[E.ds.isin(["MIT", "HUST"])]; os.makedirs(out, exist_ok=True)
    t = pd.DataFrame([q for s in ("scarce", "full") for a, b in PAIRS for q in compare(E, s, a, b)]); t.to_csv(f"{out}/rul_paired_cycles.csv", index=False, float_format="%.4f")
    known = E[(E.model == "teacher") & E.rul_ae.notna()].groupby(["setting", "ds"]).size(); r = []
    for (s, d, m), g in E.groupby(["setting", "ds", "model"]):
        if g.rul_ae.notna().any(): z = g[g.rul_ae.notna()]; r.append(dict(setting=s, ds=d, model=m, expected=known[s, d], available=len(z), missing=known[s, d] - len(z)))
    m = pd.DataFrame(r); m.to_csv(f"{out}/rul_coverage.csv", index=False); return t, m


if __name__ == "__main__":
    for x in main(sys.argv[1] if len(sys.argv) > 1 else f"{R}/tables"): print(x.round(2).to_string(index=False))

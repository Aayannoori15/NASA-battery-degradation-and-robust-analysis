"""Tables for the NASA study. python experiments/analyse_nasa.py"""
import glob, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results"); T = f"{R}/nasa"; os.makedirs(T, exist_ok=True); rng = np.random.default_rng(7); NB = 10000
CORE = ["B0005", "B0006", "B0007", "B0018"]; GAP = 20
A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/predictions/nasa_B*.csv"))], ignore_index=True); A["ae"] = 100 * (A.pred - A.soh).abs(); A["re"] = (A.rul_pred - A.rul).abs(); CELLS = sorted(A.cell.unique())
out = lambda d, n: (d.to_csv(f"{T}/{n}.csv", index=False, float_format="%.4f"), print(f"\n== {n}\n{d.round(2).to_string(index=False)}"))


def ci(v):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1); return v.mean(), *np.percentile(b, [2.5, 97.5])


# SOH error: mean over cycles, then seeds, then cells
W = A.dropna(subset=["ae"]).groupby(["model", "cell", "seed"]).ae.mean().groupby(["model", "cell"]).mean().unstack()
old = pd.read_csv(f"{T}/previous_huber_predictions.csv"); old = (100 * (old.pred - old.soh).abs()).groupby(old.cell).mean()
M = pd.DataFrame([dict(model=m, mean=ci(v)[0], lo=ci(v)[1], hi=ci(v)[2], median=v.median(), core4=v[CORE].mean(), other11=v.drop(CORE).mean(), worst=v.max(), **v) for m, v in W.iterrows()]).sort_values("mean")
M = pd.concat([M, pd.DataFrame([dict(model="previous_huber_discharge", core4=old.mean(), **old)])]); out(M, "soh_mae_pp")
P = []
for a, b in [("hybrid", "lgb_direct"), ("lgb_distilled", "lgb_direct"), ("lgb_selftrain", "lgb_direct"), ("lgb_distilled", "lgb_selftrain"), ("lgb_distilled", "hybrid"), ("hybrid", "huber_charge"), ("hybrid", "ridge_charge"), ("lgb_distilled", "huber_charge"), ("lgb_distilled", "ridge_charge")] + [(m, "hybrid") for m in W.index if m.startswith("hybrid:")]:
    d = W.loc[a] - W.loc[b]; m, lo, hi = ci(d); P.append(dict(comparison=f"{a} - {b}", diff=m, lo=lo, hi=hi, cells_better=int((d < 0).sum()), cells=len(d), core4_diff=d[CORE].mean()))
out(pd.DataFrame(P), "soh_paired_pp")
S = A.dropna(subset=["ae"]).groupby(["model", "seed", "cell"]).ae.mean().groupby(["model", "seed"]).mean().unstack(); S["sd"] = S.std(axis=1); out(S.reset_index().rename(columns=str), "soh_by_seed_pp")

X = W.drop(columns=["B0033", "B0034"]); out(pd.DataFrame([dict(model=m, mean13=X.loc[m].mean()) for m in ("hybrid", "lgb_direct", "lgb_distilled")]), "soh_without_b0033_b0034_pp")      # added after seeing the results

# Capacity 'healing': rises in consecutive cycles and over GAP cycles, and the largest one-step rise
r = []
for (m, c, s), g in A.dropna(subset=["pred"]).groupby(["model", "cell", "seed"]):
    if m not in ("hybrid", "hybrid:no_physics_loss", "lgb_direct", "lgb_distilled"): continue
    for k, v in [(m, g.pred.values)] + ([("measured", g.soh.values)] if m == "hybrid" else []): r.append(dict(series=k, cell=c, one_step=np.mean(np.diff(v) > 0), trend=np.mean(v[GAP:] - v[:-GAP] > 0.005) if len(v) > GAP else np.nan, max_jump_pp=100 * np.diff(v).max()))
Hq = pd.DataFrame(r).groupby(["series", "cell"]).trend.mean().unstack(0).dropna(); print("rising 20-cycle spans, no physics loss minus hybrid:", ci(Hq["hybrid:no_physics_loss"] - Hq["hybrid"]), len(Hq), "cells")
out(pd.DataFrame(r).groupby("series")[["one_step", "trend", "max_jump_pp"]].mean().reset_index(), "healing")

# SOH intervals, nominal 90%. Conformal: errors on the 14 other held-out cells set the width.
r = []
for m, n in [("hybrid", "Hybrid"), ("lgb_distilled", "Distilled LightGBM"), ("lgb_direct", "Direct LightGBM")]:
    for (c, s), g in A[A.model == m].groupby(["cell", "seed"]):
        o = A[(A.model == m) & (A.seed == s) & (A.cell != c)]; q = np.sort(o.groupby("cell").ae.quantile(.9)); j = min(int(np.ceil((len(q) + 1) * .9)), len(q)) - 1
        L = {"conformal, pooled cycles": np.quantile(o.ae, .9), "conformal, by cell": q[j]}
        if m == "hybrid": L["MC Dropout"] = 164.5 * g.mc_sd.values
        for k, h in L.items(): r.append(dict(method=f"{n}, {k}", cell=c, seed=s, cov=(g.ae.values <= h).mean(), width=2 * np.mean(h)))
I = pd.DataFrame(r).groupby(["method", "cell"])[["cov", "width"]].mean(); out(I.groupby("method").agg(coverage=("cov", "mean"), cells_ge90=("cov", lambda v: (v >= .9).mean()), width_pp=("width", "mean")).reset_index(), "soh_intervals")

# RUL, cells with a known end of life
K = A.dropna(subset=["re"]); r = []
for m, g in K.groupby("model"):
    v = g.groupby(["cell", "seed"]).re.mean().groupby("cell").mean(); r.append(dict(model=m, mean=v.mean(), within30=(g.re <= 30).groupby(g.cell).mean().mean(), **v))
out(pd.DataFrame(r).sort_values("mean"), "rul_mae_cycles"); out(K.groupby(["model", "cell", "seed"]).re.mean().unstack().reset_index().rename(columns=str), "rul_by_seed_cycles"); r = []; h = K[K.model == "hybrid_rul"]
for (c, s), g in h.groupby(["cell", "seed"]):
    o = h[(h.seed == s) & (h.cell != c)]; w = np.sort(o.groupby("cell").re.quantile(.9))[-1]
    for k, q in [("MC Dropout", 1.645 * g.rul_mc_sd.values), ("fixed +/-30 cycles", 30.), ("conformal, by cell", w)]: r.append(dict(method=k, cell=c, cov=(g.re.values <= q).mean(), half=np.mean(q)))
out(pd.DataFrame(r).groupby(["method", "cell"]).mean().groupby("method").mean().reset_index().rename(columns=dict(cov="coverage", half="half_width_cycles")), "rul_intervals")

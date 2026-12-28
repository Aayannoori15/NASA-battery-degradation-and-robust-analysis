"""Tables for the NASA study. python experiments/analyse_nasa.py [TABLES_FOLDER [PREDICTIONS_FOLDER]]
Needs all 15 finished cells of the run named in src/nasa.py, and records that run in run.json.
Errors are averaged over cycles within a cell and seed, then over seeds; the cell is the unit of every interval."""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "src")]; from nasa import CELLS, CORE; import nasa_run
R = os.path.join(H, "..", "results"); P_ = sys.argv[2] if len(sys.argv) > 2 else nasa_run.FOLDER; T = sys.argv[1] if len(sys.argv) > 1 else f"{R}/nasa"; os.makedirs(T, exist_ok=True); GAP, NB, SEED = 20, 10000, 7
A, REC = nasa_run.load(P_)
if os.path.exists(f"{T}/run.json"): os.remove(f"{T}/run.json")      # written again when every table is done
A["ae"] = 100 * (A.pred - A.soh).abs(); A["re"] = (A.rul_pred - A.rul).abs()
IX = np.random.default_rng(SEED).integers(0, len(CELLS), (NB, len(CELLS))).astype(np.uint8); np.savez_compressed(f"{T}/bootstrap_indices.npz", indices=IX, seed=SEED, cells=np.array(CELLS))
out = lambda d, n: (d.to_csv(f"{T}/{n}.csv", index=False, float_format="%.4f"), print(f"\n== {n}\n{d.round(3).to_string(index=False)}"))


def ci(v, level=95):
    """Mean and percentile interval of a value per cell (in CELLS order). Every call uses the same resamples."""
    v = np.asarray(v, float); assert len(v) == len(CELLS); b = v[IX].mean(1); a = (100 - level) / 2; return v.mean(), *np.percentile(b, [a, 100 - a])


# SOH error
W = A.dropna(subset=["ae"]).groupby(["model", "cell", "seed"]).ae.mean().groupby(["model", "cell"]).mean().unstack()[CELLS]; assert W.dropna(how="all").notna().all().all()
old = pd.read_csv(f"{R}/nasa/previous_huber_predictions.csv"); old = (100 * (old.pred - old.soh).abs()).groupby(old.cell).mean()
def table(models):
    q = []
    for m in models: a, lo, hi = ci(W.loc[m]); v = W.loc[m]; q.append(dict(model=m, mean=a, lo=lo, hi=hi, median=v.median(), core4=v[CORE].mean(), other11=v.drop(CORE).mean(), worst=v.max(), **v))
    return pd.DataFrame(q).sort_values("mean")
veh = [m for m in W.index if not m.startswith("lab:")]; out(pd.concat([table(veh), pd.DataFrame([dict(model="previous_huber_discharge", core4=old.mean(), **old)])]), "soh_mae_pp")
def pair(a, b, role):
    d = W.loc[a] - W.loc[b]; m, lo, hi = ci(d); r = dict(comparison=f"{a} - {b}", role=role, diff=m, lo=lo, hi=hi, lo_adj=np.nan, hi_adj=np.nan, cells_better=int((d < 0).sum()), cells=len(d), core4_diff=d[CORE].mean())
    if role == "ablation": _, r["lo_adj"], r["hi_adj"] = ci(d, 99)      # Bonferroni for five ablations
    if role == "primary": _, r["lo_adj"], r["hi_adj"] = ci(d, 97.5)     # sensitivity check: Bonferroni for the two primary comparisons
    return r
ab = [m for m in veh if m.startswith("hybrid:")]; assert len(ab) == 5
out(pd.DataFrame([pair("hybrid", "lgb_direct", "primary"), pair("lgb_distilled", "lgb_direct", "primary")] + [pair(a, b, "exploratory") for a, b in [("lgb_selftrain", "lgb_direct"), ("lgb_distilled", "lgb_selftrain"), ("lgb_distilled", "hybrid"), ("hybrid", "huber_charge"), ("hybrid", "ridge_charge"), ("lgb_direct", "huber_charge")]] + [pair(m, "hybrid", "ablation") for m in ab]), "soh_paired_pp")
S = A.dropna(subset=["ae"]).groupby(["model", "seed", "cell"]).ae.mean().groupby(["model", "seed"]).mean().unstack(); S["sd"] = S.std(axis=1); out(S.reset_index().rename(columns=str), "soh_by_seed_pp")
X = W.drop(columns=["B0033", "B0034"]); out(pd.DataFrame([dict(model=m, mean13=X.loc[m].mean()) for m in ("hybrid", "lgb_direct", "lgb_distilled")]), "soh_without_b0033_b0034_pp")
out(table([m for m in W.index if m.startswith("lab:")]), "laboratory_mae_pp"); out(pd.DataFrame([pair(f"lab:{a}", f"lab:{b}", "sensitivity") for a, b in [("hybrid", "lgb_direct"), ("lgb_distilled", "lgb_direct")]] + [pair(f"lab:{m}", m, "sensitivity") for m in ("hybrid", "lgb_direct", "lgb_distilled")]).drop(columns=["lo_adj", "hi_adj"]), "laboratory_paired_pp")

# Recovery: rises between consecutive cycles, and by more than 0.5 pp between cycles t and t + GAP. Only exact cycle numbers are compared.
def rises(c, v):
    s = pd.Series(np.asarray(v), index=np.asarray(c)).dropna(); d1, dg = s.shift(-1) - s, s.reindex(s.index + GAP).to_numpy() - s.to_numpy(); d1 = d1[np.append(np.diff(s.index) == 1, False)]; dg = dg[np.isfinite(dg)]
    return dict(one_step=(d1 > 0).mean(), step_pairs=len(d1), rises=(d1 > 0).sum(), trend=(dg > 0.005).mean() if len(dg) else np.nan, trend_pairs=len(dg), max_jump_pp=100 * d1.max())
r = []
for (m, c, s), g in A[A.model.isin(["hybrid", "hybrid:no_physics_loss", "lgb_direct", "lgb_distilled"])].groupby(["model", "cell", "seed"]):
    r.append(dict(series=m, cell=c, seed=s, **rises(g.cycle, g.pred)))
    if m == "hybrid" and s == 0: r.append(dict(series="measured", cell=c, seed=s, **rises(g.cycle, g.soh)))
Q = pd.DataFrame(r); C = Q.groupby(["series", "cell"]).mean(numeric_only=True).drop(columns="seed"); out(C.reset_index(), "recovery_by_cell")
out(Q.groupby("series").apply(lambda g: pd.Series(dict(one_step=C.loc[g.name].one_step.mean(), one_step_pooled=g.rises.sum() / g.step_pairs.sum(), trend=C.loc[g.name].trend.mean(), max_jump_pp=C.loc[g.name].max_jump_pp.mean(), cells_with_pairs=(C.loc[g.name].trend_pairs > 0).sum(), step_pairs=C.loc[g.name].step_pairs.sum(), trend_pairs=C.loc[g.name].trend_pairs.sum()))).reset_index(), "healing")
# The same on matched end points: only pairs of cycles whose measured capacities are both valid, for every series.
r = []
for (m, c, s), g in A[A.soh.notna() & A.model.isin(["hybrid", "hybrid:no_physics_loss", "lgb_direct", "lgb_distilled"])].groupby(["model", "cell", "seed"]):
    r.append(dict(series=m, cell=c, **rises(g.cycle, g.pred)))
    if m == "hybrid" and s == 0: r.append(dict(series="measured", cell=c, **rises(g.cycle, g.soh)))
M = pd.DataFrame(r).groupby(["series", "cell"]).mean(); assert M.trend_pairs.unstack(0).nunique(axis=1).eq(1).all(), "series use different spans"
out(M.groupby("series").agg(trend=("trend", "mean"), one_step=("one_step", "mean"), trend_pairs=("trend_pairs", "sum")).reset_index(), "healing_matched"); r = []
for n, X_ in [("all available spans", C), ("matched spans", M)]:
    d = (X_.loc["hybrid:no_physics_loss"].trend - X_.loc["hybrid"].trend)[CELLS]; m, lo, hi = ci(d); r.append(dict(comparison="share of rising 20-cycle spans, no physics loss - hybrid", spans=n, diff=m, lo=lo, hi=hi, cells=int(d.notna().sum())))
out(pd.DataFrame(r), "healing_paired")


def cover(q, scale=1):
    """q: one row per cycle with cell, seed, hit, half. Cell mean weights cells equally; pooled weights cycles equally."""
    c = q.groupby(["cell", "seed"]).agg(hit=("hit", "mean"), half=("half", "mean")).groupby("cell").mean()
    return dict(coverage_cell_mean=c.hit.mean(), coverage_pooled=q.hit.mean(), cells_ge90=(c.hit >= .9).mean(), runs_ge90=int((q.groupby(["cell", "seed"]).hit.mean() >= .9).sum()), runs=q.groupby(["cell", "seed"]).ngroups, width=2 * scale * c.half.mean(), cells=len(c))
# SOH intervals from the main run. Exploratory: the errors that set a cell's width come from models that had seen that cell.
r = []; E = A.dropna(subset=["ae"])
for m in ("hybrid", "lgb_distilled", "lgb_direct"):
    g = E[E.model == m]; h1, h2 = [], []
    for (c, s), q in g.groupby(["cell", "seed"]):
        o = g[(g.seed == s) & (g.cell != c)]; z = np.sort(o.groupby("cell").ae.quantile(.9)); j = min(int(np.ceil((len(z) + 1) * .9)), len(z)) - 1
        h1.append(q.assign(half=np.quantile(o.ae, .9))); h2.append(q.assign(half=z[j]))
    if m == "hybrid": r.append(dict(model=m, method="MC Dropout", **cover(g.assign(half=164.5 * g.mc_sd).assign(hit=lambda d: d.ae <= d.half))))
    for k, h in [("cross-validated, pooled cycles", h1), ("cross-validated, by cell", h2)]: h = pd.concat(h); r.append(dict(model=m, method=k, **cover(h.assign(hit=h.ae <= h.half))))
out(pd.DataFrame(r), "soh_intervals")
# Independent calibration: nine cells never used for fitting set the width for an untouched test cell.
Z = pd.concat([pd.read_csv(f"{P_}/calibration_{c}.csv") for c in CELLS]); Z["ae"] = 100 * (Z.pred - Z.soh).abs(); r = []
for m, g in Z.groupby("model"):
    h, sc = [], []
    for (c, s), q in g.groupby(["test_cell", "seed"]):
        z = q[q.role == "calibration"].groupby("cell").ae.quantile(.9); assert len(z) == 9 and c not in z.index; t = q[q.role == "test"]; h.append(t.assign(half=z.max(), hit=t.ae <= z.max())); sc.append(t.ae.quantile(.9) <= z.max())
    h = pd.concat(h); r.append(dict(model=m, mae_pp=h.groupby(["cell", "seed"]).ae.mean().groupby("cell").mean().mean(), **cover(h), tests_passed=int(np.sum(sc)), tests=len(sc)))
out(pd.DataFrame(r), "independent_calibration")

# RUL, cells with a known end of life
K = A.dropna(subset=["re"]); r = []
for m, g in K.groupby("model"): v = g.groupby(["cell", "seed"]).re.mean().groupby("cell").mean(); r.append(dict(model=m, mean=v.mean(), within30_cell_mean=(g.re <= 30).groupby([g.cell, g.seed]).mean().groupby("cell").mean().mean(), within30_pooled=(g.re <= 30).mean(), **v))
out(pd.DataFrame(r).sort_values("mean"), "rul_mae_cycles"); KV = K[K.soh.notna()]; out(KV.groupby(["model", "cell", "seed"]).re.mean().groupby(["model", "cell"]).mean().groupby("model").mean().rename("mean").reset_index().assign(windows_per_seed=int((KV[KV.model == "hybrid_rul"].seed == 0).sum())), "rul_valid_capacity_only"); out(K.groupby(["model", "cell", "seed"]).re.mean().unstack().reset_index().rename(columns=str), "rul_by_seed_cycles"); h = K[K.model == "hybrid_rul"]; q = []
for (c, s), g in h.groupby(["cell", "seed"]): q.append(g.assign(half=h[(h.seed == s) & (h.cell != c)].groupby("cell").re.quantile(.9).max()))
q = pd.concat(q); r = [("MC Dropout", h.assign(half=1.645 * h.rul_mc_sd)), ("tolerance of 30 cycles (not calibrated)", h.assign(half=30.)), ("largest score of the 4 other cells", q)]
out(pd.DataFrame([dict(method=n, **cover(d.assign(hit=d.re <= d.half))) for n, d in r]).rename(columns=dict(width="width_cycles")), "rul_intervals")
json.dump(REC, open(f"{T}/run.json", "w"), indent=1)

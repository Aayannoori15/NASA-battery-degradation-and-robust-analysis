"""Turn saved predictions into the paper's tables. python analyse.py"""
import glob, json, os
import numpy as np, pandas as pd
from common import DATASETS
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "..", "predictions"); T = os.path.join(H, "..", "tables")
rng = np.random.default_rng(7); NB = 10000
out = lambda d, n: (d.to_csv(f"{T}/{n}.csv", index=False, float_format="%.4f"), print(f"\n== {n}\n{d.round(3).to_string(index=False)}"))
main = pd.concat([pd.read_csv(f).assign(ds=d, seed=s) for d in DATASETS for s in range(3) for f in [f"{P}/pred_{d}_{s}.csv.gz"]], ignore_index=True)
main["ae"] = 100 * (main.pred - main.soh).abs(); main["ape"] = main.ae / main.soh; main["rae"] = (main.pred_rul - main.rul).abs()
test = main[main.role == "test"]
cell = test.groupby(["setting", "model", "ds", "cell", "seed"])[["ae", "ape", "rae"]].mean().groupby(["setting", "model", "ds", "cell"]).mean().reset_index()


def boot(d, col="d", by_ds=True):
    """Mean over cells, equal weight per dataset; bootstrap resamples cells within dataset."""
    g = [x[col].to_numpy() for _, x in d.groupby("ds")]
    b = np.mean([v[rng.integers(0, len(v), (NB, len(v)))].mean(1) for v in g], 0)
    return np.mean([v.mean() for v in g]), *np.percentile(b, [2.5, 97.5])


def summary(col, dsets):
    r = []
    for (s, m), g in cell[cell.ds.isin(dsets)].dropna(subset=[col]).groupby(["setting", "model"]):
        a, lo, hi = boot(g, col); r.append(dict(setting=s, model=m, **{d: g[g.ds == d][col].mean() for d in dsets}, mean=a, lo=lo, hi=hi))
    return pd.DataFrame(r).sort_values(["setting", "mean"], ascending=[False, True])


out(summary("ae", DATASETS), "soh_mae_pp"); out(summary("ape", DATASETS), "soh_mape_pct"); out(summary("rae", ["MIT", "HUST"]), "rul_mae_cycles")


def paired(col, dsets, pairs):
    r = []
    for s in ["scarce", "full"]:
        W = cell[(cell.setting == s) & cell.ds.isin(dsets)].pivot(index=["ds", "cell"], columns="model", values=col)
        for a, b in pairs:
            d = (W[a] - W[b]).dropna().rename("d").reset_index()
            for scope in ["All"] + dsets:
                q = d if scope == "All" else d[d.ds == scope]; m, lo, hi = boot(q)
                r.append(dict(setting=s, comparison=f"{a} - {b}", scope=scope, cells=len(q), diff=m, lo=lo, hi=hi, share_better=(q.d < 0).mean()))
    return pd.DataFrame(r)


PAIRS = [("lgb_distilled", "lgb_direct"), ("lgb_selftrain", "lgb_direct"), ("lgb_distilled", "lgb_selftrain"), ("teacher", "lgb_direct"), ("ridge", "lgb_direct"), ("teacher", "ridge")]
out(paired("ae", DATASETS, PAIRS), "soh_paired_pp"); out(paired("rae", ["MIT", "HUST"], PAIRS[:4] + [("lgb_direct", "countdown")]), "rul_paired_cycles")
sd = test.groupby(["setting", "model", "ds", "cell", "seed"]).ae.mean().groupby(["setting", "model", "ds", "seed"]).mean().groupby(["setting", "model", "seed"]).mean().unstack(); sd["sd"] = sd.std(axis=1)
out(sd.reset_index().rename(columns=str), "soh_by_seed_pp")
# per-seed paired primary contrast
q = test.groupby(["setting", "model", "ds", "cell", "seed"]).ae.mean().unstack("model"); q = (q.lgb_distilled - q.lgb_direct).groupby(["setting", "seed", "ds"]).mean().unstack(); q["mean"] = q.mean(axis=1); out(q.reset_index(), "primary_by_seed_pp")

# Sensitivity: test cells in a fold share one draw of labelled cells, so resample fold-by-seed training runs instead of cells.
dr = test.groupby(["setting", "model", "ds", "fold", "seed", "cell"]).ae.mean().groupby(["setting", "model", "ds", "fold", "seed"]).mean().unstack("model"); r = []
for a, b_ in [("lgb_distilled", "lgb_direct"), ("lgb_selftrain", "lgb_direct"), ("lgb_distilled", "lgb_selftrain"), ("teacher", "lgb_direct")]:
    for s in ["scarce", "full"]:
        z = (dr.loc[s, a] - dr.loc[s, b_]).rename("d").reset_index()
        for scope in ["All"] + DATASETS:
            q = z if scope == "All" else z[z.ds == scope]; m, lo, hi = boot(q); r.append(dict(setting=s, comparison=f"{a} - {b_}", scope=scope, runs=len(q), diff=m, lo=lo, hi=hi, runs_better=(q.d < 0).mean()))
out(pd.DataFrame(r), "soh_paired_by_run_pp")
ch = test[test.ds == "TJU"].copy(); ch["chemistry"] = ch.cell.str.extract(r"Dataset_\d_(\w+)_battery")[0]
out(ch.groupby(["setting", "chemistry", "model", "cell"]).ae.mean().groupby(["setting", "chemistry", "model"]).mean().unstack().reset_index(), "tju_by_chemistry_pp")

# --- ablation (seed 0) -----------------------------------------------------------------------
ab = pd.concat([pd.read_csv(f"{P}/pred_{d}_0_abl.csv.gz").assign(ds=d) for d in DATASETS]); ab["ae"] = 100 * (ab.pred - ab.soh).abs()
A = ab.groupby(["setting", "model", "ds", "cell"]).ae.mean().reset_index(); ref = test[(test.model == "teacher") & (test.seed == 0)].groupby(["setting", "ds", "cell"]).ae.mean().rename("ref").reset_index()
r = []
for (s, m), g in A.merge(ref).groupby(["setting", "model"]):
    g = g.assign(d=g.ae - g.ref); a = boot(g); r.append(dict(setting=s, variant=m.split(":")[1], mae=g.groupby("ds").ae.mean().mean(), diff=a[0], lo=a[1], hi=a[2], **{x: g[g.ds == x].d.mean() for x in DATASETS}))
out(pd.DataFrame(r), "ablation_pp")

# --- intervals -------------------------------------------------------------------------------
r = []
for s in ["scarce", "full"]:
    for d in DATASETS:
        M = main[(main.setting == s) & (main.ds == d)]
        def rec(name, g, half):
            c = pd.DataFrame(dict(cell=g.cell.values, seed=g.seed.values, cov=(g.ae.values <= half), w=2 * np.broadcast_to(half, len(g)))).groupby(["seed", "cell"]).mean()
            r.append(dict(setting=s, ds=d, method=name, coverage=c["cov"].mean(), cells_ge90=(c["cov"] >= .9).mean(), width_pp=c.w.mean()))
        t = M[(M.model == "teacher") & (M.role == "test")]; rec("Teacher, MC Dropout", t, 1.645 * 100 * t.mc_sd.values)
        e = t.groupby(["fold", "cell", "cycle"]).agg(soh=("soh", "first"), pred=("pred", "mean"), sd=("pred", "std")).reset_index(); e["ae"] = 100 * (e.pred - e.soh).abs(); e["seed"] = 0; # Repeats share labels only in the full setting, so an ensemble is meaningful only there.
        if s == "full": rec("Teacher, 3-member ensemble", e, 1.645 * 100 * e.sd.values)
        for mod, nm in [("teacher", "Teacher"), ("lgb_distilled", "Distilled LightGBM"), ("lgb_direct", "Direct LightGBM")]:
            t = M[(M.model == mod) & (M.role == "test")]; k = M[(M.model == mod) & (M.role == "cal")]
            hp, hc = np.empty(len(t)), np.empty(len(t)); fin = True
            for (f, sd_), kk in k.groupby(["fold", "seed"]):
                ix = ((t.fold == f) & (t.seed == sd_)).values; hp[ix] = np.quantile(kk.ae, .9)
                c = np.sort(kk.groupby("cell").ae.quantile(.9)); j = int(np.ceil((len(c) + 1) * .9)); fin &= j <= len(c); hc[ix] = c[min(j, len(c)) - 1]
            rec(nm + ", conformal (pooled cycles)", t, hp); rec(nm + ", conformal (by cell)", t, hc); r[-1]["enough_cells"] = fin
I = pd.DataFrame(r); out(I, "intervals_by_dataset"); out(I.groupby(["setting", "method"])[["coverage", "cells_ge90", "width_pp"]].mean().reset_index(), "intervals")

# --- NASA -----------------------------------------------------------------------------------
for fn, tn in [("pred_NASA", "nasa_mae_pp"), ("pred_NASA_nocurrent", "nasa_nocurrent_mae_pp")]:
    n = pd.read_csv(f"{P}/{fn}.csv.gz"); n["ae"] = 100 * (n.pred - n.soh).abs()
    g = n.groupby(["model", "cell", "seed"]).ae.mean().groupby(["model", "cell"]).mean().unstack(); g["mean"] = g.mean(axis=1); g["seed_sd"] = n.groupby(["model", "seed", "cell"]).ae.mean().groupby(["model", "seed"]).mean().groupby("model").std(); out(g.sort_values("mean").reset_index(), tn)

# --- leakage -------------------------------------------------------------------------------
l = pd.read_csv(f"{P}/leakage_cells.csv").groupby(["model", "scaling", "ds", "cell"])[["ae", "ape"]].mean().reset_index(); r = []
for (m, s), g in l.groupby(["model", "scaling"]):
    a = boot(g, "ae"); r.append(dict(model=m, scaling=s, **{d: g[g.ds == d].ae.mean() for d in DATASETS}, mean=a[0], lo=a[1], hi=a[2], mape=g.groupby("ds").ape.mean().mean()))
out(pd.DataFrame(r), "leakage_pp"); r = []
for m in ["LightGBM", "MLP"]:
    w = l[l.model == m].pivot(index=["ds", "cell"], columns="scaling", values="ae")
    for sc_ in ["whole-life scaling", "training-set scaling + life fraction", "whole-life scaling, no cycle index"]:
        for scope in ["All"] + DATASETS:
            z = (w[sc_] - w["training-set scaling"]).rename("d").reset_index(); z = z if scope == "All" else z[z.ds == scope]; a = boot(z); r.append(dict(model=m, inputs=sc_, scope=scope, diff=a[0], lo=a[1], hi=a[2]))
out(pd.DataFrame(r), "leakage_paired_pp")
B = pd.concat([pd.read_csv(f"{P}/budget_{d}.csv") for d in DATASETS]); r = []
for nl, q in B.groupby("labelled"):
    w = q.groupby(["ds", "cell", "model"]).ae.mean().unstack()
    for scope in ["All"] + DATASETS:
        z = w.reset_index() if scope == "All" else w.reset_index().query("ds == @scope"); v = z.assign(d=z.lgb_distilled - z.lgb_direct).dropna(subset=["d"]); a = boot(v)
        r.append(dict(labelled=nl, scope=scope, **{m: z.groupby("ds")[m].mean().mean() for m in ["lgb_direct", "lgb_distilled", "lgb_selftrain", "teacher"]}, diff=a[0], lo=a[1], hi=a[2]))
out(pd.DataFrame(r), "budget_pp")
Y = pd.concat([pd.read_csv(f"{P}/physics_{d}.csv") for d in DATASETS]).groupby(["ds", "cell", "model"]).ae.mean().unstack().join(cell[cell.setting == "scarce"].pivot(index=["ds", "cell"], columns="model", values="ae")); r = []
for a, b_ in [("teacher:no_physics", "teacher"), ("teacher:physics_labelled_only", "teacher"), ("teacher:no_physics", "lgb_direct"), ("lgb_distilled:no_physics", "lgb_distilled"), ("lgb_distilled:physics_labelled_only", "lgb_distilled"), ("lgb_distilled:no_physics", "lgb_direct"), ("lgb_distilled:physics_labelled_only", "lgb_direct")]:
    z = (Y[a] - Y[b_]).rename("d").reset_index()
    for scope in ["All"] + DATASETS:
        q = z if scope == "All" else z[z.ds == scope]; m = boot(q); r.append(dict(comparison=f"{a} - {b_}", scope=scope, mae=(Y[a].groupby("ds").mean().mean() if scope == "All" else Y[a].loc[scope].mean()), diff=m[0], lo=m[1], hi=m[2]))
out(pd.DataFrame(r), "physics_followup_pp")
# Share of the distillation gain lost when physics terms see labelled cells only, and review controls; both by cell and by training run.
raw = pd.concat([pd.read_csv(f"{P}/{k}_{d}.csv") for d in DATASETS for k in ("physics", "controls")])
base = test[(test.setting == "scarce")].groupby(["ds", "fold", "seed", "cell", "model"]).ae.mean().reset_index(); raw = pd.concat([raw, base])
byc = raw.groupby(["ds", "cell", "model"]).ae.mean().unstack(); byr = raw.groupby(["ds", "fold", "seed", "model"]).ae.mean().unstack(); r = []
for m in ["teacher", "teacher:physics_labelled_only", "teacher:no_physics", "teacher:consistency", "teacher:mlp", "teacher:mlp_no_physics", "lgb_distilled", "lgb_distilled:physics_labelled_only", "lgb_distilled:no_physics", "lgb_distilled:consistency", "lgb_distilled:mlp", "lgb_distilled:mlp_no_physics", "lgb_monotone", "lgb_selftrain"]:
    row = dict(model=m, mae=byc[m].groupby("ds").mean().mean())
    for ref in ["lgb_direct", "lgb_distilled"]:
        for nm, t in [("cell", byc), ("run", byr)]:
            a = boot((t[m] - t[ref]).rename("d").reset_index()); row.update({f"diff_vs_{ref}": a[0], f"lo_{nm}_vs_{ref}": a[1], f"hi_{nm}_vs_{ref}": a[2]}) if nm == "cell" else row.update({f"lo_run_vs_{ref}": a[1], f"hi_run_vs_{ref}": a[2]})
    r.append(row)
out(pd.DataFrame(r), "controls_pp"); r = []
for nm, t in [("cell", byc), ("run", byr)]:
    g = [(x[["lgb_direct", "lgb_distilled", "lgb_distilled:physics_labelled_only"]].to_numpy()) for _, x in t.groupby("ds")]
    b = np.mean([v[rng.integers(0, len(v), (NB, len(v)))].mean(1) for v in g], 0); sh = (b[:, 2] - b[:, 1]) / (b[:, 0] - b[:, 1]); c = np.mean([v.mean(0) for v in g], 0)
    r.append(dict(resampled=nm, share=(c[2] - c[1]) / (c[0] - c[1]), lo=np.percentile(sh, 2.5), hi=np.percentile(sh, 97.5)))
out(pd.DataFrame(r), "physics_share"); r = []
for (s, m, d), g in test[test.model.isin(["teacher", "lgb_direct", "lgb_distilled"])].groupby(["setting", "model", "ds"]): r.append(dict(setting=s, model=m, ds=d, rmse=np.sqrt((g.ae ** 2).mean()), p95=g.ae.quantile(.95)))
out(pd.DataFrame(r).pivot(index=["setting", "model"], columns="ds").pipe(lambda x: x.set_axis([f"{a}_{b}" for a, b in x.columns], axis=1)).reset_index(), "tail_error_pp")
inf = pd.DataFrame(sum([json.load(open(f)) for f in glob.glob(f"{P}/info_*.json")], [])); out(inf.groupby(["ds", "setting"])[["params", "test", "cal", "val", "fit", "s_val", "s_fit", "s_unl"]].median().reset_index(), "split_sizes")

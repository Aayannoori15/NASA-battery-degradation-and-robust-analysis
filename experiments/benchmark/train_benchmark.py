"""Main experiment: python train_benchmark.py DATASET SEED [variant ...]"""
import sys, time, json
import numpy as np, pandas as pd, torch
from sklearn.linear_model import RidgeCV
from common import *
torch.set_num_threads(1)
ds, seed = sys.argv[1], int(sys.argv[2]); ablate = sys.argv[3:]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "benchmark", "predictions"); os.makedirs(OUT, exist_ok=True)
cells = load_cells(ds); F = folds(cells); rows = []; info = []
cat = np.concatenate


def lab(ix, key="y"): return cat([cells[i][key][cells[i]["pts"]] for i in ix])


def save(role, ix, setting, model, s, r=None, sd=None):
    ci, t = points(cells, ix)
    rows.append(pd.DataFrame(dict(fold=k, role=role, setting=setting, model=model, cell=[cells[i]["id"] for i in ci], cycle=t,
                                  soh=lab(ix), pred=np.asarray(s, np.float32), rul=lab(ix, "rul"),
                                  pred_rul=np.nan if r is None else np.asarray(r, np.float32), mc_sd=np.nan if sd is None else np.asarray(sd, np.float32))))


for k in range(5):
    sp = split(cells, F, k, seed)
    for setting in ["scarce", "full"]:
        t0 = time.time(); sc_ = setting == "scarce"
        fit, val = (sp["s_fit"], sp["s_val"]) if sc_ else (sp["fit"], sp["val"]); unl = sp["s_unl"] if sc_ else np.array([], int)
        # Unlabelled cells have features, so they may inform scaling in the scarce setting.
        sc = Scaler(cells, cat([fit, unl]).astype(int)); bank = Bank(cells, sc)
        X = lambda ix: cat([tab(bank.tok[i], cells[i]["pts"]) for i in ix])
        ev = [("test", sp["test"]), ("cal", sp["cal"])]
        if ablate:
            for v in ablate:
                m = train_teacher(cells, bank, fit, val, unl, v, seed=seed)
                o = soh(m, bank, cells, sp["test"])[0]; save("test", sp["test"], setting, "teacher:" + v, o[:, 0], o[:, 1])
            print(ds, seed, k, setting, "ablation", round(time.time() - t0, 1), flush=True); continue
        T = train_teacher(cells, bank, fit, val, unl, seed=seed)
        info.append(dict(ds=ds, fold=k, setting=setting, seed=seed, params=sum(p.numel() for p in T.parameters()), train_s=time.time() - t0,
                         **{n: len(v) for n, v in sp.items()}))
        for role, ix in ev:
            o = soh(T, bank, cells, ix)[0]; mc = soh(T, bank, cells, ix, 20)
            save(role, ix, setting, "teacher", o[:, 0], o[:, 1], mc[..., 0].std(0))
        Xf, Xv, yf, yv = X(fit), X(val), lab(fit), lab(val)
        has_rul = ds in EOL; rf, rv = lab(fit, "rul") / 1000, lab(val, "rul") / 1000; okf, okv = np.isfinite(rf), np.isfinite(rv)
        direct = fit_lgb(Xf, yf, Xv, yv, seed=seed)
        rd = fit_lgb(Xf[okf], rf[okf], Xv[okv], rv[okv], seed=seed) if has_rul and okf.any() and okv.any() else None
        S = {"lgb_direct": (direct, rd)}
        if sc_:
            Xu = X(unl); w = cat([np.ones(len(yf)), np.full(len(Xu), 0.5)]); XX = cat([Xf, Xu]); o = soh(T, bank, cells, unl)[0]
            S["lgb_distilled"] = (fit_lgb(XX, cat([yf, o[:, 0]]), Xv, yv, w, seed),
                fit_lgb(cat([Xf[okf], Xu]), cat([rf[okf], o[:, 1] / 1000]), Xv[okv], rv[okv], cat([np.ones(okf.sum()), np.full(len(Xu), 0.5)]), seed) if rd else None)
            S["lgb_selftrain"] = (fit_lgb(XX, cat([yf, direct.predict(Xu)]), Xv, yv, w, seed),
                fit_lgb(cat([Xf[okf], Xu]), cat([rf[okf], rd.predict(Xu)]), Xv[okv], rv[okv], cat([np.ones(okf.sum()), np.full(len(Xu), 0.5)]), seed) if rd else None)
        else:
            # Out-of-fold soft labels: neither teacher nor control labels a cell it was fitted on.
            h = [fit[::2], fit[1::2]]; to, so, sr = {}, {}, {}
            for a, b in [(0, 1), (1, 0)]:
                Ta = train_teacher(cells, bank, h[a], val, seed=seed + 50); q = fit_lgb(X(h[a]), lab(h[a]), Xv, yv, seed=seed)
                ra = lab(h[a], "rul") / 1000; oa = np.isfinite(ra); qr = fit_lgb(X(h[a])[oa], ra[oa], Xv[okv], rv[okv], seed=seed) if rd else None
                for i in h[b]:
                    to[i] = soh(Ta, bank, cells, [i])[0]; so[i] = q.predict(X([i])); sr[i] = qr.predict(X([i])) if qr else None
            to_, so_ = cat([to[i] for i in fit]), cat([so[i] for i in fit])
            S["lgb_distilled"] = (fit_lgb(Xf, .5 * yf + .5 * to_[:, 0], Xv, yv, seed=seed), fit_lgb(Xf[okf], (.5 * rf + .5 * to_[:, 1] / 1000)[okf], Xv[okv], rv[okv], seed=seed) if rd else None)
            S["lgb_selftrain"] = (fit_lgb(Xf, .5 * yf + .5 * so_, Xv, yv, seed=seed), fit_lgb(Xf[okf], (.5 * rf + .5 * cat([sr[i] for i in fit]))[okf], Xv[okv], rv[okv], seed=seed) if rd else None)
        for n, (a, b) in S.items():
            for role, ix in ev: save(role, ix, setting, n, a.predict(X(ix)), np.maximum(b.predict(X(ix)), 0) * 1000 if b else None)
        rg = RidgeCV(np.logspace(-2, 4, 13)).fit(Xf, yf); save("test", sp["test"], setting, "ridge", rg.predict(X(sp["test"])))
        save("test", sp["test"], setting, "train_mean", np.full(len(lab(sp["test"])), yf.mean()))
        if has_rul:      # countdown: mean training life minus elapsed cycles
            life = np.nanmean([np.nanmax(cells[i]["rul"]) if np.isfinite(cells[i]["rul"]).any() else np.nan for i in cat([fit, val])])
            save("test", sp["test"], setting, "countdown", np.full(len(lab(sp["test"])), np.nan), np.maximum(life - points(cells, sp["test"])[1], 0))
        if setting == "scarce" and k == 0 and seed == 0:
            S["lgb_distilled"][0].save_model(os.path.join(OUT, f"student_{ds}.txt"))
        print(ds, seed, k, setting, round(time.time() - t0, 1), flush=True)
tag = f"{ds}_{seed}" + ("_abl" if ablate else "")
pd.concat(rows).to_csv(os.path.join(OUT, f"pred_{tag}.csv.gz"), index=False, float_format="%.6g")
if info: json.dump(info, open(os.path.join(OUT, f"info_{tag}.json"), "w"), default=float)

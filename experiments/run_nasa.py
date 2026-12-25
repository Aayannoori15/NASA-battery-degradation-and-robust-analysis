"""NASA study, leave one cell out. python experiments/run_nasa.py PART PARTS   (folds are shared between PARTS processes)
Writes to results/predictions/<nasa.RUN>/. A finished cell is skipped only if it was made from the same data and code."""
import hashlib, json, os, sys, time
import numpy as np, pandas as pd, torch
H = os.path.dirname(os.path.abspath(__file__)); S_ = os.path.join(H, "..", "src"); sys.path.insert(0, S_)
import nasa, hybrid, student
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1); part, parts = int(sys.argv[1]), int(sys.argv[2]); OUT = os.path.join(H, "..", "results", "predictions", nasa.RUN); os.makedirs(OUT, exist_ok=True)
D, DL = nasa.load(), nasa.load(lab=True); t0 = time.time(); fin = np.isfinite; known = [b for b in nasa.CELLS if fin(D[b]["rul"]).any()]
code = hashlib.sha256(b"".join(open(p, "rb").read().replace(b"\r\n", b"\n") for p in [os.path.join(S_, x) for x in ("nasa.py", "hybrid.py", "student.py")] + [os.path.abspath(__file__)])).hexdigest()
stamp = dict(data_sha256=nasa.sha(), code_sha256=code, known_life_cells=known)


def distil(D, tr, va, seed, control=False):
    """Average of measured SOH and an out-of-fold estimate: no model labels a cell it was fitted on."""
    half, soft, own = [tr[::2], tr[1::2]], {}, {}
    for a, b in [(0, 1), (1, 0)]:
        assert not set(half[a]) & set(half[b]); To = hybrid.train(D, half[a], va, seed + 50); So = student.fit(D, half[a], va, seed) if control else None
        for c in half[b]:
            soft[c] = .5 * D[c]["soh"] + .5 * hybrid.predict(To, D[c])[0, :, 0]
            if control: own[c] = .5 * D[c]["soh"] + .5 * So.predict(student.inputs(D[c]))
    return student.fit(D, tr, va, seed, soft), student.fit(D, tr, va, seed, own) if control else None


for f, te in enumerate(nasa.CELLS):
    if f % parts != part: continue
    man, csv, cal_csv = (os.path.join(OUT, n) for n in (f"nasa_{te}.json", f"nasa_{te}.csv", f"calibration_{te}.csv"))
    if os.path.exists(man):
        old = json.load(open(man)); assert all(old[k] == stamp[k] for k in ("data_sha256", "code_sha256")), f"{man} comes from other data or code: use a new nasa.RUN name"; continue
    rows, crow, splits = [], [], []
    for seed in range(3):
        rest = [str(b) for b in np.random.default_rng(100 * f + seed).permutation([b for b in nasa.CELLS if b != te])]; va, tr = rest[:3], rest[3:]; E = D[te]["elig"]; assert te not in rest
        def add(model, p=None, sd=None, r=None, rsd=None):
            q = lambda v: np.full(E.sum(), np.nan) if v is None else np.asarray(v, float)[E]
            rows.append(pd.DataFrame(dict(cell=te, seed=seed, model=model, cycle=D[te]["cycle"][E], soh=D[te]["soh"][E], pred=q(p), mc_sd=q(sd), rul=D[te]["rul"][E], rul_pred=q(r), rul_mc_sd=q(rsd))))
        T = hybrid.train(D, tr, va, seed); add("hybrid", hybrid.predict(T, D[te])[0, :, 0], hybrid.predict(T, D[te], 30)[..., 0].std(0))
        for v in list(hybrid.VARIANTS)[1:]: add("hybrid:" + v, hybrid.predict(hybrid.train(D, tr, va, seed, v), D[te])[0, :, 0])
        X = student.inputs(D[te]); add("lgb_direct", student.fit(D, tr, va, seed).predict(X)); ds, ow = distil(D, tr, va, seed, True); add("lgb_distilled", ds.predict(X)); add("lgb_selftrain", ow.predict(X))
        # Laboratory setting: the same models with the capacity-test current as an extra input
        add("lab:hybrid", hybrid.predict(hybrid.train(DL, tr, va, seed), DL[te])[0, :, 0]); XL = student.inputs(DL[te]); add("lab:lgb_direct", student.fit(DL, tr, va, seed).predict(XL)); add("lab:lgb_distilled", distil(DL, tr, va, seed)[0].predict(XL))
        # Regression baselines need no early stopping, so they use all 14 cells
        def table(cols):
            q = lambda c: np.concatenate([D[c]["hi"][:, cols], np.tile(D[c]["cond"], (len(D[c]["soh"]), 1))], 1); k = [fin(D[c]["soh"]) for c in rest]
            return np.concatenate([q(c)[m] for c, m in zip(rest, k)]), np.concatenate([D[c]["soh"][m] for c, m in zip(rest, k)]), np.concatenate([np.full(m.sum(), 100 / m.sum()) for m in k]), q(te)
        a, y, w, x = table(slice(0, 2)); add("ridge_charge", make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 11))).fit(a, y).predict(x))
        a, y, w, x = table(slice(None)); add("huber_charge", make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000)).fit(a, y, huberregressor__sample_weight=w).predict(x))
        add("train_mean", np.full(len(E), np.mean([np.nanmean(D[c]["soh"]) for c in rest])))
        # RUL: every other known-life cell is used for training by all models, none for early stopping
        kn = [c for c in rest if c in known]; v2 = [c for c in rest if c not in known][:3]; t2 = [c for c in rest if c not in v2]
        if te in known:
            Tr = hybrid.train(D, t2, v2, seed); add("hybrid_rul", r=hybrid.predict(Tr, D[te])[0, :, 1], rsd=hybrid.predict(Tr, D[te], 30)[..., 1].std(0))
            life = np.mean([np.nanmax(D[c]["rul"] + D[c]["cycle"]) for c in kn]); add("rul_countdown", r=np.maximum(life - D[te]["cycle"], 0))
            a, y, _ = student.stack(D, kn, key="rul"); add("rul_lgb", r=np.maximum(student.lgb.train({**student.PARAMS, "seed": seed}, student.lgb.Dataset(a, y), 100).predict(X), 0))
        # Independent calibration: nine cells are set aside before anything is fitted, so five remain for fitting and early stopping
        pm = [str(b) for b in np.random.default_rng(5000 + 100 * f + seed).permutation(rest)]; cal, cf, cv = pm[:9], pm[9:13], pm[13:]; assert not set(cal + [te]) & set(cf + cv) and te not in cal
        mh, ml = hybrid.train(D, cf, cv, seed), student.fit(D, cf, cv, seed)
        for c in cal + [te]:
            for m, p in [("hybrid", hybrid.predict(mh, D[c])[0, :, 0]), ("lgb_direct", ml.predict(student.inputs(D[c])))]:
                k = fin(D[c]["soh"]); crow.append(pd.DataFrame(dict(test_cell=te, seed=seed, model=m, role="test" if c == te else "calibration", cell=c, cycle=D[c]["cycle"][k], soh=D[c]["soh"][k], pred=np.asarray(p)[k])))
        splits.append(dict(seed=seed, test=te, fit=tr, validation=va, rul_fit=t2 if te in known else None, rul_validation=v2 if te in known else None, cal_calibration=cal, cal_fit=cf, cal_validation=cv))
        print(te, seed, round(time.time() - t0), flush=True)
    pd.concat(rows).to_csv(csv, index=False, float_format="%.6g"); pd.concat(crow).to_csv(cal_csv, index=False, float_format="%.6g")
    json.dump({**stamp, "splits": splits}, open(man, "w"), indent=1)

"""NASA study, leave one cell out. python experiments/run_nasa.py PART PARTS  (folds are shared between PARTS processes)"""
import os, sys, time
import numpy as np, pandas as pd, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "src"))
import nasa, hybrid, student
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1); part, parts = int(sys.argv[1]), int(sys.argv[2]); D = nasa.load(); t0 = time.time()
for f, te in enumerate(nasa.CELLS):
    out = os.path.join(H, "..", "results", "predictions", f"nasa_{te}.csv"); rows = []
    if f % parts != part or os.path.exists(out): continue        # finished cells are kept, so a stopped run can resume
    for seed in range(3):
        rest = list(np.random.default_rng(100 * f + seed).permutation([b for b in nasa.CELLS if b != te])); va, tr = rest[:3], rest[3:]
        def add(model, p, sd=np.nan, r=np.nan, rsd=np.nan): rows.append(pd.DataFrame(dict(cell=te, seed=seed, model=model, cycle=D[te]["cycle"], soh=D[te]["soh"], pred=p, mc_sd=sd, rul=D[te]["rul"], rul_pred=r, rul_mc_sd=rsd)))
        T = hybrid.train(D, tr, va, seed); mc = hybrid.predict(T, D[te], 30); add("hybrid", hybrid.predict(T, D[te])[0, :, 0], mc[..., 0].std(0))
        if np.isfinite(D[te]["rul"]).any():       # RUL model: every other known-life cell is used for training, none for early stopping
            v2 = [b for b in rest if not np.isfinite(D[b]["rul"]).any()][:3]; Tr = hybrid.train(D, [b for b in rest if b not in v2], v2, seed); mr = hybrid.predict(Tr, D[te], 30)
            add("hybrid_rul", np.nan, r=hybrid.predict(Tr, D[te])[0, :, 1], rsd=mr[..., 1].std(0))
        S = student.fit(D, tr, va, seed); X = student.inputs(D[te]); add("lgb_direct", S.predict(X))
        half = [tr[::2], tr[1::2]]; soft, own = {}, {}
        for a, b in [(0, 1), (1, 0)]:             # out-of-fold labels: no model labels a cell it was fitted on
            To, So = hybrid.train(D, half[a], va, seed + 50), student.fit(D, half[a], va, seed)
            for c in half[b]: soft[c] = .5 * D[c]["soh"] + .5 * hybrid.predict(To, D[c])[0, :, 0]; own[c] = .5 * D[c]["soh"] + .5 * So.predict(student.inputs(D[c]))
        add("lgb_distilled", student.fit(D, tr, va, seed, soft).predict(X)); add("lgb_selftrain", student.fit(D, tr, va, seed, own).predict(X))
        Q = lambda c: np.concatenate([D[c]["hi"][:, :2], np.tile(D[c]["cond"], (len(D[c]["soh"]), 1))], 1); y = np.concatenate([D[c]["soh"] for c in rest])
        add("ridge_charge", make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 11))).fit(np.concatenate([Q(c) for c in rest]), y).predict(Q(te))); G = lambda c: np.concatenate([D[c]["hi"], np.tile(D[c]["cond"], (len(D[c]["soh"]), 1))], 1); w = np.concatenate([np.full(len(D[c]["soh"]), 100 / len(D[c]["soh"])) for c in rest])
        hub = make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000)).fit(np.concatenate([G(c) for c in rest]), y, huberregressor__sample_weight=w); add("huber_charge", hub.predict(G(te)))
        known = [c for c in rest if np.isfinite(D[c]["rul"]).any()]      # RUL baselines: known-life cells only
        life = np.mean([np.nanmax(D[c]["rul"] + D[c]["cycle"]) for c in known]); add("rul_countdown", np.nan, r=np.maximum(life - D[te]["cycle"], 0))
        A = np.concatenate([student.inputs(D[c])[np.isfinite(D[c]["rul"])] for c in known]); b_ = np.concatenate([D[c]["rul"][np.isfinite(D[c]["rul"])] for c in known])
        add("rul_lgb", np.nan, r=student.lgb.train({**student.PARAMS, "seed": seed}, student.lgb.Dataset(A, b_), 100).predict(X))
        add("train_mean", np.full(len(D[te]["soh"]), np.mean([D[c]["soh"].mean() for c in rest])))
        for v in list(hybrid.VARIANTS)[1:]: add("hybrid:" + v, hybrid.predict(hybrid.train(D, tr, va, seed, v), D[te])[0, :, 0])
        print(te, seed, round(time.time() - t0), flush=True)
    pd.concat(rows).to_csv(out, index=False, float_format="%.6g")

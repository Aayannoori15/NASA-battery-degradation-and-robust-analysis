"""NASA study, leave one cell out. python experiments/run_nasa.py PART PARTS  (folds are shared between PARTS processes)"""
import os, sys, time
import numpy as np, pandas as pd, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "src"))
import nasa, hybrid, student
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1); part, parts = int(sys.argv[1]), int(sys.argv[2]); D = nasa.load(); rows = []; t0 = time.time()
for f, te in enumerate(nasa.CELLS):
    if f % parts != part: continue
    for seed in range(3):
        rest = list(np.random.default_rng(100 * f + seed).permutation([b for b in nasa.CELLS if b != te])); va, tr = rest[:3], rest[3:]
        def add(model, p, sd=np.nan): rows.append(pd.DataFrame(dict(cell=te, seed=seed, model=model, cycle=D[te]["cycle"], soh=D[te]["soh"], pred=p, mc_sd=sd)))
        T = hybrid.train(D, tr, va, seed); mc = hybrid.predict(T, D[te], 30); add("hybrid", hybrid.predict(T, D[te])[0], mc.std(0))
        S = student.fit(D, tr, va, seed); X = student.inputs(D[te]); add("lgb_direct", S.predict(X))
        half = [tr[::2], tr[1::2]]; soft, own = {}, {}
        for a, b in [(0, 1), (1, 0)]:             # out-of-fold labels: no model labels a cell it was fitted on
            To, So = hybrid.train(D, half[a], va, seed + 50), student.fit(D, half[a], va, seed)
            for c in half[b]: soft[c] = .5 * D[c]["soh"] + .5 * hybrid.predict(To, D[c])[0]; own[c] = .5 * D[c]["soh"] + .5 * So.predict(student.inputs(D[c]))
        add("lgb_distilled", student.fit(D, tr, va, seed, soft).predict(X)); add("lgb_selftrain", student.fit(D, tr, va, seed, own).predict(X))
        Q = lambda c: np.concatenate([D[c]["hi"][:, :2], np.tile(D[c]["cond"], (len(D[c]["soh"]), 1))], 1); y = np.concatenate([D[c]["soh"] for c in rest])
        add("ridge_charge", make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 11))).fit(np.concatenate([Q(c) for c in rest]), y).predict(Q(te))); add("train_mean", np.full(len(D[te]["soh"]), np.mean([D[c]["soh"].mean() for c in rest])))
        for v in list(hybrid.VARIANTS)[1:]: add("hybrid:" + v, hybrid.predict(hybrid.train(D, tr, va, seed, v), D[te])[0])
        print(te, seed, round(time.time() - t0), flush=True)
    pd.concat(rows).to_csv(os.path.join(H, "..", "results", "errors", f"nasa_predictions_{part}.csv"), index=False, float_format="%.6g")

"""Exploratory: repeat the scarce setting with 16 and 32 labelled cells. python train_budget.py DATASET"""
import sys
import numpy as np, pandas as pd, torch
from common import *
torch.set_num_threads(1); ds = sys.argv[1]; cells = load_cells(ds); F = folds(cells); rows = []; cat = np.concatenate
lab = lambda ix: cat([cells[i]["y"][cells[i]["pts"]] for i in ix])
for nl in (16, 32):
    for k in range(5):
        for seed in range(3):
            sp = split(cells, F, k, seed); dev = cat([sp["val"], sp["fit"]]); nv = max(2, nl // 4)
            val, fit, unl = dev[:nv], dev[nv:nl], dev[nl:]
            sc = Scaler(cells, cat([fit, unl]).astype(int)); bank = Bank(cells, sc); X = lambda ix: cat([tab(bank.tok[i], cells[i]["pts"]) for i in ix])
            T = train_teacher(cells, bank, fit, val, unl, seed=seed); Xf, yf, Xv, yv = X(fit), lab(fit), X(val), lab(val)
            d = fit_lgb(Xf, yf, Xv, yv, seed=seed); P = dict(teacher=soh(T, bank, cells, sp["test"])[0][:, 0], lgb_direct=d.predict(X(sp["test"])))
            if len(unl):
                XX = cat([Xf, X(unl)]); w = cat([np.ones(len(yf)), np.full(len(XX) - len(yf), .5)])
                P["lgb_distilled"] = fit_lgb(XX, cat([yf, soh(T, bank, cells, unl)[0][:, 0]]), Xv, yv, w, seed).predict(X(sp["test"]))
                P["lgb_selftrain"] = fit_lgb(XX, cat([yf, d.predict(X(unl))]), Xv, yv, w, seed).predict(X(sp["test"]))
            ci = np.concatenate([[cells[i]["id"]] * len(cells[i]["pts"]) for i in sp["test"]])
            for m, p in P.items(): rows.append(pd.DataFrame(dict(cell=ci, ae=100 * np.abs(p - lab(sp["test"])))).groupby("cell").ae.mean().reset_index().assign(ds=ds, labelled=nl, fold=k, seed=seed, model=m))
        print(ds, nl, k, flush=True)
pd.concat(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "benchmark", "predictions", f"budget_{ds}.csv"), index=False, float_format="%.6g")

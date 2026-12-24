"""Controls asked for in review, scarce setting: python train_controls.py DATASET
monotone LightGBM; MLP teacher with and without the physics terms; hybrid teacher with a non-physics loss on unlabelled cells."""
import sys
import numpy as np, pandas as pd, torch
from common import *
torch.set_num_threads(1); ds = sys.argv[1]; cells = load_cells(ds); F = folds(cells); rows = []; cat = np.concatenate
lab = lambda ix: cat([cells[i]["y"][cells[i]["pts"]] for i in ix])
for k in range(5):
    for seed in range(3):
        sp = split(cells, F, k, seed); fit, val, unl, te = sp["s_fit"], sp["s_val"], sp["s_unl"], sp["test"]
        sc = Scaler(cells, cat([fit, unl]).astype(int)); bank = Bank(cells, sc); X = lambda ix: cat([tab(bank.tok[i], cells[i]["pts"]) for i in ix])
        Xf, yf, Xv, yv, Xu, Xt = X(fit), lab(fit), X(val), lab(val), X(unl), X(te); w = cat([np.ones(len(yf)), np.full(len(Xu), .5)]); P = {}
        mono = [0] * Xf.shape[1]; mono[64] = -1                      # column 64 is the cycle number
        P["lgb_monotone"] = lgb.train({**LGB, "seed": seed, "monotone_constraints": mono}, lgb.Dataset(Xf, yf), 300, valid_sets=[lgb.Dataset(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)]).predict(Xt)
        for name, v, c in [("mlp", "mlp", 0.), ("mlp_no_physics", "mlp_no_physics", 0.), ("consistency", "no_physics", 1.)]:
            T = train_teacher(cells, bank, fit, val, unl, v, seed=seed, cons=c); P["teacher:" + name] = soh(T, bank, cells, te)[0][:, 0]
            P["lgb_distilled:" + name] = fit_lgb(cat([Xf, Xu]), cat([yf, soh(T, bank, cells, unl)[0][:, 0]]), Xv, yv, w, seed).predict(Xt)
        ci = cat([[cells[i]["id"]] * len(cells[i]["pts"]) for i in te])
        for m, p in P.items(): rows.append(pd.DataFrame(dict(cell=ci, ae=100 * np.abs(p - lab(te)))).groupby("cell").ae.mean().reset_index().assign(ds=ds, fold=k, seed=seed, model=m))
    print(ds, k, flush=True)
pd.concat(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "benchmark", "predictions", f"controls_{ds}.csv"), index=False, float_format="%.6g")

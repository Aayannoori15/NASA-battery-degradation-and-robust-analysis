"""Follow-up to the ablation, scarce setting: is the gain from the physics terms or from the unlabelled cells they reach?
python train_physics.py DATASET"""
import sys
import numpy as np, pandas as pd, torch
from common import *
torch.set_num_threads(1); ds = sys.argv[1]; cells = load_cells(ds); F = folds(cells); rows = []; cat = np.concatenate
lab = lambda ix: cat([cells[i]["y"][cells[i]["pts"]] for i in ix])
for k in range(5):
    for seed in range(3):
        sp = split(cells, F, k, seed); fit, val, unl, te = sp["s_fit"], sp["s_val"], sp["s_unl"], sp["test"]
        sc = Scaler(cells, cat([fit, unl]).astype(int)); bank = Bank(cells, sc); X = lambda ix: cat([tab(bank.tok[i], cells[i]["pts"]) for i in ix])
        XX = cat([X(fit), X(unl)]); w = cat([np.ones(len(lab(fit))), np.full(len(XX) - len(lab(fit)), .5)]); P = {}
        for name, v, pool in [("no_physics", "no_physics", unl), ("physics_labelled_only", "full", ())]:
            T = train_teacher(cells, bank, fit, val, pool, v, seed=seed); P["teacher:" + name] = soh(T, bank, cells, te)[0][:, 0]
            P["lgb_distilled:" + name] = fit_lgb(XX, cat([lab(fit), soh(T, bank, cells, unl)[0][:, 0]]), X(val), lab(val), w, seed).predict(X(te))
        ci = cat([[cells[i]["id"]] * len(cells[i]["pts"]) for i in te])
        for m, p in P.items(): rows.append(pd.DataFrame(dict(cell=ci, ae=100 * np.abs(p - lab(te)))).groupby("cell").ae.mean().reset_index().assign(ds=ds, fold=k, seed=seed, model=m))
    print(ds, k, flush=True)
pd.concat(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "benchmark", "predictions", f"physics_{ds}.csv"), index=False, float_format="%.6g")

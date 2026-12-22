"""Does scaling each test cell by its whole life flatter the error? python leakage_check.py"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from common import *
torch.set_num_threads(1); rows = []


def mlp(X, y, Xv, yv, Xt, seed, steps=1500):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); mu, sd = y.mean(), y.std()
    m = nn.Sequential(nn.Linear(X.shape[1], 60), nn.GELU(), nn.Linear(60, 60), nn.GELU(), nn.Dropout(.1), nn.Linear(60, 32), nn.GELU(), nn.Linear(32, 1))
    X, Xv, Xt = (torch.tensor(a, dtype=torch.float32) for a in (X, Xv, Xt)); Y = torch.tensor((y - mu) / sd, dtype=torch.float32)
    opt = torch.optim.Adam(m.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps); best = (9, None)
    for s in range(steps):
        m.train(); b = torch.from_numpy(rng.integers(0, len(X), 256)); l = nn.functional.mse_loss(m(X[b])[:, 0], Y[b]); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if (s + 1) % 100 == 0:
            m.eval()
            with torch.no_grad(): e = np.abs(m(Xv)[:, 0].numpy() * sd + mu - yv).mean(); p = m(Xt)[:, 0].numpy() * sd + mu
            if e < best[0]: best = (e, p)
    return best[1]


for ds in DATASETS:
    cells = load_cells(ds); F = folds(cells)
    inp = [np.concatenate([c["x"], np.arange(len(c["y"]))[:, None]], 1) for c in cells]          # 16 features + cycle index
    whole = [2 * (a - a.min(0)) / np.maximum(a.max(0) - a.min(0), 1e-12) - 1 for a in inp]        # as in the released loader
    for k in range(5):
        for seed in range(3):
            sp = split(cells, F, k, seed); A = np.concatenate([inp[i][cells[i]["pts"]] for i in sp["fit"]]); m, s = A.mean(0), A.std(0) + 1e-9
            V = {"training-set scaling": [np.clip((a - m) / s, -8, 8) for a in inp], "whole-life scaling": whole, "life fraction only": [w[:, 16:] for w in whole]}
            # Two controls that separate the leaked life fraction from per-cell feature scaling.
            V["training-set scaling + life fraction"] = [np.concatenate([a, w[:, 16:]], 1) for a, w in zip(V["training-set scaling"], whole)]
            V["whole-life scaling, no cycle index"] = [w[:, :16] for w in whole]
            y = lambda ix: np.concatenate([cells[i]["y"][cells[i]["pts"]] for i in ix])
            for n, Z in V.items():
                X = lambda ix: np.concatenate([Z[i][cells[i]["pts"]] for i in ix])
                P = {"LightGBM": fit_lgb(X(sp["fit"]), y(sp["fit"]), X(sp["val"]), y(sp["val"]), seed=seed).predict(X(sp["test"]))}
                P["MLP"] = mlp(X(sp["fit"]), y(sp["fit"]), X(sp["val"]), y(sp["val"]), X(sp["test"]), seed)
                cid = np.concatenate([[cells[i]["id"]] * len(cells[i]["pts"]) for i in sp["test"]]); yt = y(sp["test"])
                for mod, p in P.items():
                    g = pd.DataFrame(dict(cell=cid, ae=100 * np.abs(p - yt), ape=100 * np.abs(p - yt) / yt)).groupby("cell").mean().reset_index()
                    rows.append(g.assign(ds=ds, fold=k, seed=seed, scaling=n, model=mod))
        print(ds, k, flush=True)
pd.concat(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "predictions", "leakage_cells.csv"), index=False, float_format="%.6g")

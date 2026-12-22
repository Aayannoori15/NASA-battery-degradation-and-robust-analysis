"""NASA study: raw within-cycle curves, leave one cell out. python train_nasa.py [nocurrent]
`nocurrent` replaces measured current by the nominal 2 A (post hoc test for a sensor-offset shortcut)."""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.signal import savgol_filter
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import fit_lgb, LGB, os, lgb
torch.set_num_threads(1); NOCUR = "nocurrent" in sys.argv
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..", "..", "..")
raw = pd.read_csv(f"{ROOT}/data/nasa_discharge_multimodal.csv").sort_values(["Battery", "id_cycle", "Time"])
F15 = ["r_internal_mohm", "v_at_60s", "v_at_300s", "v_at_600s", "dvdt_mv_per_s", "band_39_38_s", "wh_window", "i_rms", "t_rise_k",
       "temp_at_600s", "dtdt_mk_per_s", "thermal_dose_kh", "ohmic_heat_wh", "arrhenius_x1e4", "heat_per_wh"]
feat = pd.read_csv(f"{ROOT}/outputs/cycle_features.csv"); L, NT, GAP = 64, 12, 20
cells = {}
for b, g in raw.groupby("Battery"):
    C, y = [], []
    for _, q in g.groupby("id_cycle"):
        t = q.Time.to_numpy() - q.Time.iloc[0]; grid = np.linspace(0, 600, L)
        v, i, T = (np.interp(grid, t, q[c].to_numpy()) for c in ["Voltage_measured", "Current_measured", "Temperature_measured"])
        if NOCUR: i = np.full(L, -2.0)
        dv = savgol_filter(v, 11, 2, deriv=1, delta=grid[1])
        C.append([v, i, T, np.log1p(np.abs(i) / np.maximum(np.abs(dv), 1e-5) / 3600)]); y.append(q.Capacity.iloc[0] / 2.0)   # 4th: dQ/dV
    f = feat[feat.Battery == b].sort_values("cycle")[F15].to_numpy().copy(); assert len(f) == len(y)
    if NOCUR: f[:, F15.index("i_rms")] = 2.0
    tr = np.stack([f[max(0, k - 11):k + 1].mean(0) for k in range(len(f))])
    cells[b] = dict(c=np.array(C, np.float32), y=np.array(y), f15=f, f=np.concatenate([f, f - f[:3].mean(0), tr, np.arange(len(f))[:, None] / 1000], 1))


class Net(nn.Module):
    def __init__(s, d=32, p=0.1, cnn=True, lstm=True, trans=True):
        super().__init__(); s.use = cnn, lstm, trans
        s.enc = nn.Sequential(nn.Conv1d(8, d, 7, 2, 3), nn.GELU(), nn.Conv1d(d, d, 5, 2, 2), nn.GELU(), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(4 * d, d)) \
            if cnn else nn.Sequential(nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(64, d))
        s.lstm = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True); s.pos = nn.Parameter(torch.zeros(1, NT, d))
        s.tr = nn.TransformerEncoderLayer(d, 4, 2 * d, p, batch_first=True, norm_first=True); s.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(p), nn.Linear(2 * d, 1))
    def forward(s, x):
        B = len(x); h = e = s.enc(x.reshape(B * NT, 8, L)).view(B, NT, -1)
        if s.use[1]: h = h + s.lstm(h)[0]
        if s.use[2]: h = s.tr(h + s.pos)
        return s.head(torch.cat([h[:, -1], e[:, -1]], 1))[:, 0]


def train(tr, seed, phys=True, steps=300, **kw):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); A = np.concatenate([cells[b]["c"] for b in tr])
    m, s = A.mean((0, 2), keepdims=True), A.std((0, 2), keepdims=True) + 1e-6
    ds = np.concatenate([cells[b]["c"] - cells[b]["c"][:3].mean(0) for b in tr]).std((0, 2), keepdims=True) + 1e-6
    def prep(b):
        c = cells[b]["c"]; return torch.from_numpy(np.clip(np.concatenate([(c - m) / s, (c - c[:3].mean(0)) / ds], 1), -8, 8).astype(np.float32))
    Z = {b: prep(b) for b in tr}; Y = np.concatenate([cells[b]["y"] for b in tr]); mu, sd = Y.mean(), Y.std(); net = Net(**kw)
    win = lambda z, k: z[torch.from_numpy(np.maximum(k[:, None] - np.arange(NT - 1, -1, -1), 0))]
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.15)
    for _ in range(steps):
        xs, ys, p0, p1 = [], [], [], []
        for b in tr:
            k = rng.integers(0, len(Z[b]), 16); xs.append(win(Z[b], k)); ys.append((cells[b]["y"][k] - mu) / sd)
            j = rng.integers(0, len(Z[b]) - GAP, 6); p0.append(win(Z[b], j)); p1.append(win(Z[b], j + GAP))
        n = 16 * len(tr); net.train(); o = net(torch.cat(xs + (p0 + p1 if phys else [])))
        loss = nn.functional.smooth_l1_loss(o[:n], torch.tensor(np.concatenate(ys), dtype=torch.float32), beta=.5)
        if phys: a = o[n:]; h = len(a) // 2; loss = loss + .2 * torch.relu(a[h:] - a[:h]).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    net.eval()
    def f(b):
        with torch.no_grad(): return net(win(prep(b), np.arange(len(cells[b]["y"])))).numpy() * sd + mu
    f.params = sum(p.numel() for p in net.parameters()); return f


def tree(tr, tgt, key, seed):      # three cells: too few for a validation cell, so the tree count is fixed
    X = np.concatenate([cells[b][key] for b in tr]); return lgb.train({**LGB, "seed": seed}, lgb.Dataset(X, tgt), 150)


rows = []; t0 = time.time()
for te in cells:
    tr = [b for b in cells if b != te]; y = np.concatenate([cells[b]["y"] for b in tr])
    def add(model, seed, p): rows.append(pd.DataFrame(dict(cell=te, seed=seed, model=model, cycle=np.arange(len(p)) + 1, soh=cells[te]["y"], pred=p)))
    add("train_mean", 0, np.full(len(cells[te]["y"]), y.mean()))
    for key, n in [("f15", "huber_15"), ("f", "huber_history")]:
        h = make_pipeline(StandardScaler(), HuberRegressor(alpha=1e-4 if key == "f15" else 1.0, max_iter=5000)).fit(np.concatenate([cells[b][key] for b in tr]), y); add(n, 0, h.predict(cells[te][key]))
    for seed in range(5):
        add("lgb_direct", seed, tree(tr, y, "f", seed).predict(cells[te]["f"])); T = train(tr, seed); add("teacher", seed, T(te))
        oof = np.concatenate([train([a for a in tr if a != b], seed + 50)(b) for b in tr])
        add("lgb_distilled", seed, tree(tr, .5 * y + .5 * oof, "f", seed).predict(cells[te]["f"]))
        so = np.concatenate([tree([a for a in tr if a != b], np.concatenate([cells[a]["y"] for a in tr if a != b]), "f", seed).predict(cells[b]["f"]) for b in tr])
        add("lgb_selftrain", seed, tree(tr, .5 * y + .5 * so, "f", seed).predict(cells[te]["f"]))
        for n, kw in {"no_physics": dict(phys=False), "no_cnn": dict(cnn=False), "no_bilstm": dict(lstm=False), "no_transformer": dict(trans=False)}.items():
            if not NOCUR: add("teacher:" + n, seed, train(tr, seed, **kw)(te))
        print(te, seed, round(time.time() - t0), T.params, flush=True)
pd.concat(rows).to_csv(os.path.join(H, "..", "predictions", "pred_NASA_nocurrent.csv.gz" if NOCUR else "pred_NASA.csv.gz"), index=False, float_format="%.6g")

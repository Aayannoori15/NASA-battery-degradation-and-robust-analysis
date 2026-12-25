"""Shared data loading, splits and models for the distillation study."""
import os
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import lightgbm as lgb

BENCH = os.environ.get("PINN4SOH_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external", "PINN4SOH", "data"))
DATASETS = ["XJTU", "TJU", "MIT", "HUST"]
EOL = {"MIT": 0.85, "HUST": 0.82}      # SOH limit used for RUL
W, STRIDE, GAP = 16, 8, 40             # history tokens, cycles per token, physics gap
START = 10                             # cycles needed for the reference value
MAXPTS = 200                           # evaluation/training points per cell


def load_cells(ds):
    cells = []
    for p in sorted((q.as_posix() for q in Path(BENCH, f"{ds} data").glob("**/*.csv"))):
        d = pd.read_csv(p).replace([np.inf, -np.inf], np.nan).ffill()
        rel = Path(p).relative_to(Path(BENCH, f"{ds} data")).as_posix()      # same batch names on every system
        nom = {"XJTU": 2.0, "MIT": 1.1, "HUST": 1.1, "TJU": 2.5 if "Dataset_3" in p else 3.5}[ds]
        group = rel.split("/")[0] if "/" in rel else (rel.split("_")[0] if ds == "XJTU" else "all")
        x = d.iloc[:, :16].to_numpy(float)
        # A constant-input cell has undefined skew/kurtosis; zero is neutral.
        x = np.nan_to_num(x)
        y = d.capacity.to_numpy(float) / nom
        n = len(y)
        rul = np.full(n, np.nan)
        if ds in EOL:
            sm = pd.Series(y).rolling(5, center=True, min_periods=1).median().to_numpy()
            hit = np.where(sm <= EOL[ds])[0]
            if len(hit):
                rul = (hit[0] - np.arange(n)).astype(float); rul[rul < 0] = np.nan
        chem = np.zeros(3)
        if ds == "TJU": chem[int(rel.split("Dataset_")[1][0]) - 1] = 1
        pts = np.arange(START, n)
        if len(pts) > MAXPTS: pts = np.unique(np.linspace(START, n - 1, MAXPTS).round().astype(int))
        cells.append(dict(id=f"{ds}/{rel[:-4]}", group=group, x=x, y=y, rul=rul, chem=chem, pts=pts))
    return cells


def folds(cells, k=5, seed=2026):
    """Cell-level folds, stratified by batch. Same folds for every model."""
    rng = np.random.default_rng(seed); f = np.empty(len(cells), int); nxt = 0
    for g in sorted({c["group"] for c in cells}):
        ix = rng.permutation([i for i, c in enumerate(cells) if c["group"] == g])
        for i in ix: f[i] = nxt % k; nxt += 1
    return f


def split(cells, fold, k, seed, n_lab=8):
    f = folds(cells); test = np.where(f == k)[0]; rest = np.where(f != k)[0]
    rng = np.random.default_rng(1000 + k)               # calibration set is fixed per fold
    rest = rng.permutation(rest); nc = round(0.15 * len(cells))
    cal, dev = rest[:nc], rest[nc:]
    r2 = np.random.default_rng(10 * k + seed); dev = r2.permutation(dev)
    nv = max(2, round(0.15 * len(dev)))
    return dict(test=test, cal=cal, val=dev[:nv], fit=dev[nv:],
                s_val=dev[:2], s_fit=dev[2:n_lab], s_unl=dev[n_lab:])


class Scaler:
    """Location and scale from the given (training) cells only."""
    def __init__(self, cells, ix):
        X = np.concatenate([cells[i]["x"][cells[i]["pts"]] for i in ix])
        D = np.concatenate([cells[i]["x"][cells[i]["pts"]] - cells[i]["x"][:START].mean(0) for i in ix])
        self.m, self.s = X.mean(0), X.std(0) + 1e-9
        self.ds = D.std(0) + 1e-9
    def tokens(self, c):
        z = np.clip((c["x"] - self.m) / self.s, -8, 8)
        d = np.clip((c["x"] - c["x"][:START].mean(0)) / self.ds, -8, 8)
        n = np.arange(len(z))[:, None] / 1000.0
        return np.concatenate([z, d, n, np.repeat(c["chem"][None], len(z), 0)], 1).astype(np.float32)


def tab(tok, pts):
    """Student inputs: current cycle, change from cell start, trailing means and trailing change."""
    z, d = tok[:, :16], tok[:, 16:32]
    cs = np.concatenate([np.zeros((1, 16)), np.cumsum(z, 0)])
    def mean(w):
        a = np.maximum(pts + 1 - w, 0); return (cs[pts + 1] - cs[a]) / (pts + 1 - a)[:, None]
    lag = z[pts] - z[np.maximum(pts - STRIDE * (W - 1), 0)]
    return np.concatenate([z[pts], d[pts], mean(32), lag, tok[pts, 32:]], 1).astype(np.float32)


class Teacher(nn.Module):
    def __init__(self, c, d=48, cnn=True, lstm=True, trans=True, gru=False, p=0.1, w=W):
        super().__init__()
        self.inp = nn.Linear(c, d)
        self.cnn = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.GELU(), nn.Dropout(p),
                                 nn.Conv1d(d, d, 3, padding=1), nn.GELU()) if cnn else None
        self.lstm = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True) if lstm else None
        self.gru = nn.GRU(d, d, batch_first=True) if gru else None
        if trans:
            self.pos = nn.Parameter(torch.zeros(1, w, d))
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, p, batch_first=True,
                                            norm_first=True, activation="gelu"), 1, enable_nested_tensor=False)
        else: self.tr = None
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))
    def forward(self, x):
        h = e = self.inp(x)
        if self.cnn is not None: h = h + self.cnn(h.transpose(1, 2)).transpose(1, 2)
        if self.lstm is not None: h = h + self.lstm(h)[0]
        if self.gru is not None: h = h + self.gru(h)[0]
        if self.tr is not None: h = self.tr(h + self.pos)
        return self.head(torch.cat([h[:, -1], e[:, -1]], 1))       # [scaled SOH, RUL/1000]


class MLPTeacher(nn.Module):
    """No sequence blocks: current step, history mean and change over the history."""
    def __init__(self, c, d=64, p=0.1, **_):
        super().__init__(); self.net = nn.Sequential(nn.Linear(3 * c, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))
    def forward(self, x): return self.net(torch.cat([x[:, -1], x.mean(1), x[:, -1] - x[:, 0]], 1))


VARIANTS = {"full": {}, "no_cnn": dict(cnn=False), "no_bilstm": dict(lstm=False), "no_transformer": dict(trans=False),
            "no_physics": {}, "mlp": {}, "mlp_no_physics": {}, "cnn_gru": dict(lstm=False, trans=False, gru=True)}


class Bank:
    """All cells of one dataset as one tensor, so history windows are cheap to gather."""
    def __init__(self, cells, sc):
        self.tok = [sc.tokens(c) for c in cells]
        self.off = np.concatenate([[0], np.cumsum([len(t) for t in self.tok])])
        self.T = torch.from_numpy(np.concatenate(self.tok)); self.back = STRIDE * np.arange(W - 1, -1, -1)
    def win(self, ci, t):
        ix = np.maximum(t[:, None] - self.back[None], 0) + self.off[ci][:, None]
        return self.T[torch.from_numpy(ix)]


def points(cells, ix):
    return (np.concatenate([np.full(len(cells[i]["pts"]), i) for i in ix]), np.concatenate([cells[i]["pts"] for i in ix]))


def predict(m, bank, cells, ix, mc=0):
    ci, t = points(cells, ix); m.eval()
    if mc:
        for q in m.modules():
            if isinstance(q, nn.Dropout): q.train()
    out = []
    with torch.no_grad():
        for _ in range(mc or 1):
            out.append(torch.cat([m(bank.win(ci[a:a + 2048], t[a:a + 2048])) for a in range(0, len(ci), 2048)]).numpy())
    return np.stack(out)


def train_teacher(cells, bank, fit, val, unl=(), variant="full", steps=500, bs=128, seed=0, lr=2e-3, cons=0.0):
    """cons > 0 adds a non-physics loss on the same cells: predictions should agree under input noise."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ys = np.concatenate([cells[i]["y"][cells[i]["pts"]] for i in fit]); mu, sd = ys.mean(), ys.std() + 1e-6
    m = (MLPTeacher if variant.startswith("mlp") else Teacher)(bank.T.shape[1], **VARIANTS[variant]); phys = not variant.endswith("no_physics")
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    ci, t = points(cells, fit); pool = [i for i in list(fit) + list(unl) if len(cells[i]["y"]) > START + GAP + 1]
    vy = np.concatenate([cells[i]["y"][cells[i]["pts"]] for i in val]); best = (1e9, None)
    hub = nn.SmoothL1Loss(beta=0.5)
    for s in range(steps):
        m.train(); b = rng.integers(0, len(ci), bs)
        y = torch.tensor(np.array([(cells[c]["y"][k] - mu) / sd for c, k in zip(ci[b], t[b])]), dtype=torch.float32)
        r = torch.tensor(np.array([cells[c]["rul"][k] / 1000 for c, k in zip(ci[b], t[b])]), dtype=torch.float32)
        x = bank.win(ci[b], t[b])
        if phys:
            pc = rng.choice(pool, 32); pt = np.array([rng.integers(START, len(cells[c]["y"]) - GAP) for c in pc])
            x = torch.cat([x, bank.win(pc, pt), bank.win(pc, pt + GAP)])
        o = m(x); loss = hub(o[:bs, 0], y); ok = torch.isfinite(r)
        if ok.any(): loss = loss + 0.5 * hub(o[:bs][ok, 1], r[ok])
        if phys:
            a, c2 = o[bs:bs + 32], o[bs + 32:]
            loss = loss + 0.2 * torch.relu(c2[:, 0] - a[:, 0]).mean()                       # SOH trend may not rise
            if ok.any(): loss = loss + 0.2 * (a[:, 1] - c2[:, 1] - GAP / 1000).abs().mean()  # RUL falls with cycles
        if cons:
            pc = rng.choice(pool, 64); xc = bank.win(pc, np.array([rng.integers(START, len(cells[c]["y"])) for c in pc]))
            u, v_ = m(torch.cat([xc + 0.1 * torch.randn_like(xc), xc + 0.1 * torch.randn_like(xc)])).chunk(2)
            loss = loss + cons * nn.functional.mse_loss(u, v_)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if (s + 1) % 100 == 0:
            e = np.abs(predict(m, bank, cells, val)[0][:, 0] * sd + mu - vy).mean()
            if e < best[0]: best = (e, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1]); m.mu, m.sd = mu, sd
    return m


def soh(m, bank, cells, ix, mc=0):
    o = predict(m, bank, cells, ix, mc); o = o.copy(); o[..., 0] = o[..., 0] * m.sd + m.mu; o[..., 1] = np.maximum(o[..., 1], 0) * 1000
    return o


LGB = dict(objective="l2", learning_rate=0.05, num_leaves=15, min_child_samples=20, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=1, verbose=-1, deterministic=True)


def fit_lgb(X, y, Xv, yv, w=None, seed=0, trees=300):
    return lgb.train({**LGB, "seed": seed}, lgb.Dataset(X, y, weight=w), trees, valid_sets=[lgb.Dataset(Xv, yv)],
                     callbacks=[lgb.early_stopping(40, verbose=False)])

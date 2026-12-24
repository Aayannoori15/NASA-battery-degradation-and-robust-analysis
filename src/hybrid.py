"""The proposed model: 1D-CNN + BiLSTM + Transformer with physics inputs and a monotonic-ageing loss."""
import numpy as np, torch, torch.nn as nn

HIST, SEG, GAP, REF = 32, 24, 20, 3       # cycles of history, windows per training segment, physics gap, reference cycles


class Hybrid(nn.Module):
    """x: raw charging curves of consecutive cycles; h: health indicators and test conditions for the same cycles.
    CNN reads each curve; BiLSTM and Transformer read the last HIST cycles; the head predicts the newest cycle."""
    def __init__(self, n_hi, d=32, p=0.1, cnn=True, lstm=True, trans=True, hi=True):
        super().__init__(); self.flags = dict(cnn=cnn, lstm=lstm, trans=trans, hi=hi)
        self.cnn = nn.Sequential(nn.Conv1d(8, d, 7, 2, 3), nn.GELU(), nn.Conv1d(d, d, 5, 2, 2), nn.GELU(), nn.Dropout(p),
                                 nn.Conv1d(d, d, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(8 * d, d))
        self.flat = nn.Sequential(nn.AvgPool1d(16), nn.Flatten(), nn.Linear(32, d))      # replaces the CNN in its ablation
        self.phys = nn.Sequential(nn.Linear(n_hi, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d)); self.cond = nn.Linear(3, d)
        self.lstm = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True); self.pos = nn.Parameter(torch.zeros(1, HIST, d))
        self.trans = nn.TransformerEncoderLayer(d, 4, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))   # scaled SOH, RUL/100
    def encode(self, x, h, c):
        e = (self.cnn if self.flags["cnn"] else self.flat)(x) + self.cond(c)
        return e + self.phys(h) if self.flags["hi"] else e
    def sequence(self, e):                       # e: (batch, HIST, d), past cycles only
        z = e
        if self.flags["lstm"]: z = z + self.lstm(z)[0]
        if self.flags["trans"]: z = self.trans(z + self.pos)
        return self.head(torch.cat([z[:, -1], e[:, -1]], 1))


VARIANTS = {"full": {}, "no_cnn": dict(cnn=False), "no_bilstm": dict(lstm=False), "no_transformer": dict(trans=False), "no_physics_inputs": dict(hi=False), "no_physics_loss": {}}


class Prep:
    """Scaling from training cells only. Each cycle also carries its change from the cell's first cycles."""
    def __init__(self, D, tr):
        C = np.concatenate([D[b]["curves"] for b in tr]); H = np.concatenate([D[b]["hi"] for b in tr]); ref = lambda a: a - a[:REF].mean(0)
        self.cm, self.cs = C.mean((0, 2), keepdims=True), C.std((0, 2), keepdims=True) + 1e-6; self.hm, self.hs = H.mean(0), H.std(0) + 1e-6
        self.cd = np.concatenate([ref(D[b]["curves"]) for b in tr]).std((0, 2), keepdims=True) + 1e-6; self.hd = np.concatenate([ref(D[b]["hi"]) for b in tr]).std(0) + 1e-6
    def __call__(self, d):
        c, h = d["curves"], d["hi"]; n = len(c); clip = lambda a: np.clip(a, -6, 6).astype(np.float32)
        x = clip(np.concatenate([(c - self.cm) / self.cs, (c - c[:REF].mean(0)) / self.cd], 1)); g = clip(np.concatenate([(h - self.hm) / self.hs, (h - h[:REF].mean(0)) / self.hd], 1))
        k = np.concatenate([np.tile([(d["cond"][0] - 24) / 20, (d["cond"][1] - 2) / 2], (n, 1)), d["cycle"][:, None] / 200], 1).astype(np.float32)
        return tuple(torch.from_numpy(a) for a in (x, g, k))


def _windows(n, first, last):                    # history indices for cycles first..last-1, padded with the first cycle
    return torch.from_numpy(np.maximum(np.arange(first, last)[:, None] - np.arange(HIST - 1, -1, -1), 0))


def train(D, tr, va, seed=0, variant="full", steps=200, per=8, lr=2e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); prep = Prep(D, tr); Z = {b: prep(D[b]) for b in list(tr) + list(va)}
    Y = np.concatenate([D[b]["soh"] for b in tr]); mu, sd = Y.mean(), Y.std(); net = Hybrid(Z[tr[0]][1].shape[1], **VARIANTS[variant]); use = variant != "no_physics_loss"
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15); best = (np.inf, None)
    for s in range(steps):
        net.train(); X, W, T, R, P, off = [], [], [], [], [], 0
        for b in rng.choice(tr, per):            # cells drawn equally, so long records do not dominate
            n = len(D[b]["soh"]); a = rng.integers(0, max(1, n - SEG + 1)); e = min(n, a + SEG); f = max(0, a - HIST + 1)
            X.append([z[f:e] for z in Z[b]]); W.append(torch.clamp(_windows(n, a, e) - f, min=0) + off); m = sum(map(len, T))
            T.append((D[b]["soh"][a:e] - mu) / sd); R.append(D[b]["rul"][a:e] / 100); off += e - f
            if e - a > GAP: P.append(torch.arange(m, m + e - a - GAP))
        emb = net.encode(*[torch.cat(q) for q in zip(*X)]); o = net.sequence(emb[torch.cat(W)])
        r = torch.tensor(np.concatenate(R), dtype=torch.float32); ok = torch.isfinite(r); loss = nn.functional.smooth_l1_loss(o[:, 0], torch.tensor(np.concatenate(T), dtype=torch.float32), beta=0.5)
        if ok.any(): loss = loss + 0.5 * nn.functional.smooth_l1_loss(o[ok, 1], r[ok], beta=0.5)
        if use and P:
            i = torch.cat(P); loss = loss + 0.2 * torch.relu(o[i + GAP, 0] - o[i, 0]).mean()          # SOH trend over GAP cycles may not rise
            j = i[ok[i] & ok[i + GAP]]
            if len(j): loss = loss + 0.2 * (o[j, 1] - o[j + GAP, 1] - GAP / 100).abs().mean()         # RUL falls by one per cycle
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if (s + 1) % 25 == 0:
            v = np.mean([np.abs(_forward(net, Z[b])[0][:, 0] * sd + mu - D[b]["soh"]).mean() for b in va])
            if v < best[0]: best = (v, {k: q.clone() for k, q in net.state_dict().items()})
    net.load_state_dict(best[1]); net.prep, net.mu, net.sd = prep, mu, sd; return net


def _forward(net, z, mc=0):
    net.eval()
    if mc: [m.train() for m in net.modules() if isinstance(m, nn.Dropout)]
    w = _windows(len(z[0]), 0, len(z[0]))
    with torch.no_grad(): return np.stack([net.sequence(net.encode(*z)[w]).numpy() for _ in range(mc or 1)])


def predict(net, d, mc=0):
    """(passes, cycles, 2): SOH and RUL in cycles."""
    o = _forward(net, net.prep(d), mc); return np.stack([o[..., 0] * net.sd + net.mu, np.maximum(o[..., 1], 0) * 100], -1)

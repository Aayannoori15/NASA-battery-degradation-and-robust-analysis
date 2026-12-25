"""The proposed model: 1D-CNN + BiLSTM + Transformer with physics inputs and a monotonic-ageing loss."""
import numpy as np, torch, torch.nn as nn

HIST, SEG, GAP, REF = 32, 24, 20, 3       # windows of history, windows per training segment, physics gap (cycles), reference windows


class Hybrid(nn.Module):
    """x: raw charging curves of consecutive cycles; h: health indicators and test conditions for the same cycles.
    CNN reads each curve; BiLSTM and Transformer read the last HIST cycles; the head predicts the newest cycle."""
    def __init__(self, n_hi, n_cond=2, d=32, p=0.1, cnn=True, lstm=True, trans=True, hi=True):
        super().__init__(); self.flags = dict(cnn=cnn, lstm=lstm, trans=trans, hi=hi)
        self.cnn = nn.Sequential(nn.Conv1d(8, d, 7, 2, 3), nn.GELU(), nn.Conv1d(d, d, 5, 2, 2), nn.GELU(), nn.Dropout(p),
                                 nn.Conv1d(d, d, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(8 * d, d))
        self.flat = nn.Sequential(nn.AvgPool1d(16), nn.Flatten(), nn.Linear(32, d))      # replaces the CNN in its ablation
        self.phys = nn.Sequential(nn.Linear(n_hi, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d)); self.cond = nn.Linear(n_cond, d)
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
        k = np.concatenate([np.tile(d["cond"], (n, 1)), d["cycle"][:, None] / 200], 1).astype(np.float32)
        return tuple(torch.from_numpy(a) for a in (x, g, k))


def _windows(n, first, last):                    # history indices for windows first..last-1, padded with the first window
    return torch.from_numpy(np.maximum(np.arange(first, last)[:, None] - np.arange(HIST - 1, -1, -1), 0))


def gap_pairs(cycle, elig, gap=GAP):
    """Positions (i, j) within one cell with cycle[j] == cycle[i] + gap, both eligible. Missing end points are skipped."""
    cycle = np.asarray(cycle); at = {int(c): k for k, c in enumerate(cycle)}
    p = [(k, at[int(c) + gap]) for k, c in enumerate(cycle) if int(c) + gap in at and elig[k] and elig[at[int(c) + gap]]]
    return np.array(p, dtype=np.int64).reshape(-1, 2)


def loss_terms(o, y, r, pairs, physics=True):
    """o: (n, 2) scaled SOH and RUL/100; y, r: targets, nan where unknown; pairs: (m, 2) positions GAP cycles apart."""
    a, b = torch.isfinite(y), torch.isfinite(r); hub = nn.functional.smooth_l1_loss; loss = o.sum() * 0
    if a.any(): loss = loss + hub(o[a, 0], y[a], beta=0.5)
    if b.any(): loss = loss + 0.5 * hub(o[b, 1], r[b], beta=0.5)
    if physics and len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]; loss = loss + 0.2 * torch.relu(o[j, 0] - o[i, 0]).mean()       # SOH trend may not rise
        k = b[i] & b[j]
        if k.any(): loss = loss + 0.2 * (o[i[k], 1] - o[j[k], 1] - GAP / 100).abs().mean()               # RUL falls by one per cycle
    return loss


def train(D, tr, va, seed=0, variant="full", steps=200, per=8, lr=2e-3):
    assert not set(tr) & set(va); tr = list(tr)
    torch.manual_seed(seed); rng = np.random.default_rng(seed); prep = Prep(D, tr); Z = {b: prep(D[b]) for b in tr + list(va)}
    Y = np.concatenate([D[b]["soh"] for b in tr]); mu, sd = np.nanmean(Y), np.nanstd(Y); net = Hybrid(Z[tr[0]][1].shape[1], Z[tr[0]][2].shape[1], **VARIANTS[variant])
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15); best = (np.inf, None)
    for s in range(steps):
        net.train(); X, W, T, R, P, off, m = [], [], [], [], [], 0, 0
        for b in rng.choice(tr, per):            # cells drawn equally, so long records do not dominate
            d = D[b]; n = len(d["cycle"]); a = rng.integers(0, max(1, n - SEG + 1)); e = min(n, a + SEG); f = max(0, a - HIST + 1)
            X.append([z[f:e] for z in Z[b]]); W.append(torch.clamp(_windows(n, a, e) - f, min=0) + off); off += e - f
            T.append((d["soh"][a:e] - mu) / sd); R.append(d["rul"][a:e] / 100); P.append(gap_pairs(d["cycle"][a:e], d["elig"][a:e]) + m); m += e - a
        emb = net.encode(*[torch.cat(q) for q in zip(*X)]); o = net.sequence(emb[torch.cat(W)]); t32 = lambda v: torch.tensor(np.concatenate(v), dtype=torch.float32)
        loss = loss_terms(o, t32(T), t32(R), torch.from_numpy(np.concatenate(P)), variant != "no_physics_loss")
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if (s + 1) % 25 == 0:
            v = np.mean([np.nanmean(np.abs(_forward(net, Z[b])[0][:, 0] * sd + mu - D[b]["soh"])) for b in va])
            if v < best[0]: best = (v, {k: q.clone() for k, q in net.state_dict().items()})
    net.load_state_dict(best[1]); net.prep, net.mu, net.sd = prep, mu, sd; return net


def _forward(net, z, mc=0):
    net.eval()
    if mc: [m.train() for m in net.modules() if isinstance(m, nn.Dropout)]
    w = _windows(len(z[0]), 0, len(z[0]))
    with torch.no_grad(): return np.stack([net.sequence(net.encode(*z)[w]).numpy() for _ in range(mc or 1)])


def predict(net, d, mc=0):
    """(passes, windows, 2): SOH and RUL in cycles. Rows before the third window are not valid estimates (see elig)."""
    o = _forward(net, net.prep(d), mc); return np.stack([o[..., 0] * net.sd + net.mu, np.maximum(o[..., 1], 0) * 100], -1)

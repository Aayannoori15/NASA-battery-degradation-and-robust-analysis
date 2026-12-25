"""NASA cells: turn raw charging records into partial-charge windows, health indicators and labels.

Inputs at any cycle depend only on that charge and earlier ones. Capacity-quality checks look at the whole record,
so they mark labels (`label_ok`) and never decide which charges enter the history."""
import hashlib, os
import numpy as np, pandas as pd
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "..", "data", "nasa_charge_windows.npz")
RUN = "run3"                                                      # name of the current run's output folder
CORE = ["B0005", "B0006", "B0007", "B0018"]                       # the previous project's cells
CELLS = CORE + [f"B00{i}" for i in (25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36)]
V0, SPAN, L = 3.8, 3000.0, 64                                     # start voltage, window length (s), samples per curve
ICC_S, REF = 60.0, 3                                              # s after current starts used for the reference current; reference windows
EOL = 0.7                                                         # 1.4 Ah of 2 Ah
HI = ["cc_time_s", "window_charge_ah", "r_dc_ohm", "t_mean_c", "t_rise_c", "thermal_stress", "thermal_stress_cum",
      "v_300s", "v_900s", "i_end", "dqdv_peak", "dqdv_peak_v", "cv_charge_ah", "start_v"]


def window(t, v, i, T):
    """One charge -> 4 curves (V, I/I_cc, T, dQ/dV) on a time grid and the health indicators, or None if unusable.
    Uses no sample later than SPAN seconds after the window starts; the estimate is available at that moment."""
    t, v, i, T = (np.asarray(a, float) for a in (t, v, i, T))
    on = np.where(i > 0.5)[0]
    if not len(on): return None
    s = np.where((v >= V0) & (i > 0.5))[0]; s = s[s > on[0]]
    if not len(s) or t[-1] - t[s[0]] < SPAN: return None          # the charge must still be running, or resting, at the cut-off
    s = s[0]; end = np.searchsorted(t, t[s] + SPAN, side="right"); t, v, i, T = t[:end], v[:end], i[:end], T[:end]
    if end - s < 20: return None
    early = (t >= t[on[0]]) & (t <= t[on[0]] + ICC_S) & (i > 0.5); icc = np.median(i[early])
    g = np.linspace(0, SPAN, L); x = t - t[s]                     # past the last sample np.interp holds its value
    V, I, Te = (np.interp(g, x, a) for a in (v, i, T)); dt = g[1]
    q = np.concatenate([[0], np.cumsum((I[1:] + I[:-1]) / 2 * dt)]) / 3600
    dv = savgol_filter(V, 9, 2, deriv=1, delta=dt)
    ic = np.where(V < 4.19, (I / 3600) / np.maximum(dv, 2e-5), 0.0)        # dQ/dV in Ah/V, defined in the CC part only
    cc = np.where(V >= 4.195)[0]; cc = g[cc[0]] if len(cc) else SPAN
    j = max(on[0] - 1, 0); r = (v[on[0]] - v[j]) / max(i[on[0]] - i[j], 0.3)
    stress = np.exp(-(30000 / 8.314) * (1 / (Te + 273.15) - 1 / 298.15)).mean() * SPAN / 3600   # Arrhenius-weighted hours, 30 kJ/mol
    hi = [cc, q[-1], r, Te.mean(), Te.max() - Te[0], stress, 0.0, np.interp(300, g, V), np.interp(900, g, V), I[-1] / icc,
          ic.max(), V[ic.argmax()], q[-1] - np.interp(cc, g, q), v[on[0]]]
    return np.array([V, I / icc, Te, np.log1p(ic)], np.float32), hi


def history(windows):
    """Usable windows in time order -> curves and indicators, with thermal stress accumulated so far."""
    h = np.array([w[1] for w in windows], float); h[:, 6] = np.cumsum(h[:, 5]); return np.array([w[0] for w in windows]), h.astype(np.float32)


def label_quality(capacity):
    """Capacity more than 0.25 Ah from a centred 25-cycle median is a measurement fault. Looks ahead: labels only."""
    c = pd.Series(np.asarray(capacity, float)); return ((c - c.rolling(25, center=True, min_periods=4).median()).abs() <= 0.25).to_numpy()


def build(src, file=FILE):
    """src: folder of the cleaned NASA set (metadata.csv and data/*.csv). Returns the reason for every excluded cycle."""
    m = pd.read_csv(f"{src}/metadata.csv"); m["Capacity"] = pd.to_numeric(m.Capacity, errors="coerce"); out, log = {}, []
    for b in CELLS:
        rows, last, k = [], None, 0
        for _, r in m[m.battery_id == b].sort_values("test_id").iterrows():
            if r.type == "charge": last = r
            if r.type != "discharge": continue
            k += 1; q = pd.read_csv(f"{src}/data/{r.filename}"); a = np.abs(q.Current_measured); load = np.median(a[a > 0.3]) if (a > 0.3).any() else np.nan
            if last is None: log.append((b, k, "input", "no charge before this discharge")); continue
            c = pd.read_csv(f"{src}/data/{last.filename}"); last = None
            w = window(c.Time, c.Voltage_measured, c.Current_measured, c.Temperature_measured)
            if w is None: log.append((b, k, "input", "no complete charging window")); continue
            rows.append((k, r.Capacity, load, r.ambient_temperature, w))
        curves, hi = history([x[4] for x in rows]); ok = label_quality([x[1] for x in rows])
        log += [(b, x[0], "label", f"capacity {x[1]:.2f} Ah is far from its neighbours") for x, g in zip(rows, ok) if not g]
        out |= {f"{b}_curves": curves, f"{b}_hi": hi, f"{b}_capacity": np.array([x[1] for x in rows]), f"{b}_label_ok": ok, f"{b}_cycle": np.array([x[0] for x in rows]),
                f"{b}_ambient": np.array(float(rows[0][3])), f"{b}_test_current": np.array(float(round(np.median([x[2] for x in rows])))), f"{b}_total": np.array(k)}
    np.savez_compressed(file, **out); return pd.DataFrame(log, columns=["cell", "cycle", "excluded", "reason"])


def load(lab=False, file=FILE):
    """Per cell: curves, hi, cycle, cond (inputs); elig (three windows seen); soh (nan where the label is faulty or elig is False); rul.
    lab=True adds the capacity-test current, which a vehicle would not have."""
    z = np.load(file); D = {}
    for b in CELLS:
        g = lambda k: z[f"{b}_{k}"]; n = len(g("cycle")); c = g("cycle"); s = g("capacity") / 2; ok = g("label_ok"); elig = np.arange(n) >= REF - 1
        m = pd.Series(s[ok]).rolling(5, center=True, min_periods=1).median().to_numpy(); hit = np.where(m < EOL)[0]; rul = np.full(n, np.nan)
        if len(hit) and m[0] >= EOL: r = c[ok][hit[0]] - c; rul = np.where((r >= 0) & elig, r, np.nan)      # unknown if never reached, or below at the start
        D[b] = dict(curves=g("curves"), hi=g("hi"), cycle=c, cond=np.array([(g("ambient") - 24) / 20] + ([(g("test_current") - 2) / 2] if lab else [])),
                    elig=elig, soh=np.where(ok & elig, s, np.nan), rul=rul, total=int(g("total")))
    return D


def sha(file=FILE): return hashlib.sha256(open(file, "rb").read()).hexdigest()

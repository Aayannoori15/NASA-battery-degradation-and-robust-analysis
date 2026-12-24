"""NASA cells: turn raw charging records into partial-charge windows, health indicators and labels."""
import os
import numpy as np, pandas as pd
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "..", "data", "nasa_charge_windows.npz")
CORE = ["B0005", "B0006", "B0007", "B0018"]                       # the previous project's cells
CELLS = CORE + [f"B00{i}" for i in (25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36)]
V0, SPAN, L = 3.8, 3000.0, 64                                     # start voltage, window length (s), samples per curve
HI = ["cc_time_s", "window_charge_ah", "r_dc_ohm", "t_mean_c", "t_rise_c", "thermal_stress", "thermal_stress_cum",
      "v_300s", "v_900s", "i_end", "dqdv_peak", "dqdv_peak_v", "cv_charge_ah", "start_v"]


def window(t, v, i, T):
    """One charge -> 4 curves (V, I/I_cc, T, dQ/dV) on a time grid and the health indicators. None if unusable."""
    on = np.where(i > 0.5)[0]
    if len(on) < 20: return None
    s = np.where((v >= V0) & (i > 0.5))[0]; s = s[s > on[0]]
    if not len(s) or t[-1] - t[s[0]] < SPAN: return None
    s = s[0]; icc = np.median(i[on][:max(10, len(on) // 3)]); g = np.linspace(0, SPAN, L); x = t - t[s]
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


def build(src):
    """src: folder of the cleaned NASA set (metadata.csv and data/*.csv)."""
    m = pd.read_csv(f"{src}/metadata.csv"); m["Capacity"] = pd.to_numeric(m.Capacity, errors="coerce"); out = {}
    for b in CELLS:
        rows, last, k = [], None, 0
        for _, r in m[m.battery_id == b].sort_values("test_id").iterrows():
            if r.type == "charge": last = r
            if r.type != "discharge": continue
            k += 1; q = pd.read_csv(f"{src}/data/{r.filename}"); a = np.abs(q.Current_measured); load = np.median(a[a > 0.3]) if (a > 0.3).any() else np.nan
            if last is None: continue
            c = pd.read_csv(f"{src}/data/{last.filename}"); last = None
            w = window(c.Time.values, c.Voltage_measured.values, c.Current_measured.values, c.Temperature_measured.values)
            rows.append((k, r.Capacity, load, r.ambient_temperature, w))
        cap = pd.Series([x[1] for x in rows], dtype=float); med = cap.rolling(25, center=True, min_periods=4).median()   # wide enough to outvote a run of aborted discharges
        good = ((cap - med).abs() <= 0.25).to_numpy() & np.array([x[4] is not None for x in rows]); R = [x for x, g in zip(rows, good) if g]
        h = np.array([x[4][1] for x in R]); h[:, 6] = np.cumsum(h[:, 5])
        out |= {f"{b}_curves": np.array([x[4][0] for x in R]), f"{b}_hi": h.astype(np.float32), f"{b}_soh": np.array([x[1] / 2 for x in R]),
                f"{b}_cycle": np.array([x[0] for x in R]), f"{b}_cond": np.array([R[0][3], round(float(np.median([x[2] for x in R])))], float),
                f"{b}_dropped": np.array([len(rows) - len(R), k])}
    np.savez_compressed(FILE, **out)


EOL = 0.7                                                          # 1.4 Ah of 2 Ah


def load():
    z = np.load(FILE); D = {b: {k: z[f"{b}_{k}"] for k in ("curves", "hi", "soh", "cycle", "cond", "dropped")} for b in CELLS}
    for d in D.values():      # RUL: cycles until the 5-cycle median first falls below EOL; unknown (nan) if never, or if already below at the start
        s = pd.Series(d["soh"]).rolling(5, center=True, min_periods=1).median().to_numpy(); hit = np.where(s < EOL)[0]
        d["rul"] = np.full(len(s), np.nan)
        if len(hit) and s[0] >= EOL: r = d["cycle"][hit[0]] - d["cycle"]; d["rul"] = np.where(r >= 0, r, np.nan)
    return D

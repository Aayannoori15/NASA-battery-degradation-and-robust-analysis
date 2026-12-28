"""Estimate SOH and RUL for one cell from its raw charging records, with checks on the input."""
import warnings
import numpy as np, torch
import hybrid, nasa, student


def load_hybrid(path):
    c = torch.load(path, weights_only=True); net = hybrid.Hybrid(c["n_hi"], c["n_cond"]); net.load_state_dict(c["state"]); net.prep = hybrid.Prep.__new__(hybrid.Prep)
    for k, v in c["scaling"].items(): setattr(net.prep, k, np.array(v, dtype=c["dtypes"][k]))
    net.mu, net.sd = c["mu"], c["sd"]; return net


def cell(charges, ambient_c):
    """charges: time-ordered list of dicts with cycle, time_s, voltage_v, current_a (charging positive) and temperature_c.
    Malformed input raises ValueError. A well-formed charge without a full window (3,000 s after 3.8 V) is skipped and listed in `skipped`."""
    if ambient_c is None or not np.isfinite(ambient_c): raise ValueError("ambient temperature in deg C is missing")
    W, cyc, skipped, last = [], [], [], None
    for c in charges:
        miss = [k for k in ("cycle", "time_s", "voltage_v", "current_a", "temperature_c") if k not in c]
        if miss: raise ValueError(f"charge record lacks {miss}")
        n = c["cycle"]
        if isinstance(n, bool) or not np.isscalar(n) or not np.isfinite(n) or float(n) != int(n) or n < 1: raise ValueError(f"cycle number {n!r} is not a positive whole number")
        a = [np.asarray(c[k], float) for k in ("time_s", "voltage_v", "current_a", "temperature_c")]
        if len({len(x) for x in a}) != 1 or not all(np.isfinite(x).all() for x in a): raise ValueError(f"cycle {c['cycle']}: columns differ in length or contain missing values")
        if (np.diff(a[0]) < 0).any(): raise ValueError(f"cycle {c['cycle']}: time runs backwards")
        if last is not None and n <= last: raise ValueError("cycle numbers must increase")
        last = int(n)
        w = nasa.window(*a)
        if w is None: skipped.append(last)
        else: W.append(w); cyc.append(last)
    if len(W) < nasa.REF: raise ValueError(f"{len(W)} usable charging windows; at least {nasa.REF} are needed for the reference")
    curves, hi = nasa.history(W); return dict(curves=curves, hi=hi, cycle=np.array(cyc), skipped=skipped, cond=np.array([(ambient_c - 24) / 20]), elig=np.arange(len(W)) >= nasa.REF - 1)


def predict(charges, ambient_c, net=None, booster=None):
    """One dict per window from the third usable one on."""
    d = cell(charges, ambient_c); e = d["elig"]; out = {"cycle": d["cycle"][e].tolist()}
    if d["skipped"]: warnings.warn(f"skipped charges without a full window: cycles {d['skipped']}")
    if net is not None: o = hybrid.predict(net, d)[0][e]; out |= {"hybrid_soh": o[:, 0].tolist(), "hybrid_rul_cycles": o[:, 1].tolist()}
    if booster is not None: out["lightgbm_soh"] = booster.predict(student.inputs(d)[e]).tolist()
    return out

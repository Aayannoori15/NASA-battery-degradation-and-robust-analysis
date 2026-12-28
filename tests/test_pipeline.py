"""Checks on cycle gaps, look-ahead, held-out cells and the C export. Run: python -m pytest tests"""
import glob, json, os, sys
import numpy as np, pytest, torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(R, "src"))
import nasa, hybrid, student


def charge(n=700, dt=6.0, seed=0):
    """A synthetic constant-current, constant-voltage charge."""
    rng = np.random.default_rng(seed); t = np.arange(n) * dt; v = np.minimum(3.6 + 0.6 * (t / 2400) ** 0.6, 4.2); i = np.where(v < 4.2, 1.5, 1.5 * np.exp(-(t - t[np.argmax(v >= 4.2)]) / 1500)); v[0], i[0] = 3.4, 0
    return t, v + rng.normal(0, 1e-3, n), i, 25 + 3 * t / t[-1]


# --- cycle gaps -------------------------------------------------------------------------------------------------------
def test_only_exact_gaps_are_paired():
    assert hybrid.gap_pairs([1, 21, 30], [True] * 3).tolist() == [[0, 1]]
    assert hybrid.gap_pairs([1, 21, 30], [False, True, True]).tolist() == []           # an ineligible end point is skipped
    assert hybrid.gap_pairs([1, 2, 3], [True] * 3).shape == (0, 2)


def test_correct_rul_has_no_penalty_and_missing_rul_is_masked():
    p = torch.from_numpy(hybrid.gap_pairs([1, 21, 30], [True] * 3)); r = torch.tensor([.60, .40, .31]); y = torch.zeros(3); o = torch.stack([y, r], 1)
    assert hybrid.loss_terms(o, y, r, p).item() == pytest.approx(0, abs=1e-6)
    q = o.clone(); q[1, 1] = 9.; assert hybrid.loss_terms(q, y, torch.full((3,), float("nan")), p).item() == pytest.approx(0, abs=1e-6)


def test_rising_soh_is_penalised():
    p = torch.from_numpy(hybrid.gap_pairs([1, 21], [True] * 2)); n = torch.full((2,), float("nan"))
    assert hybrid.loss_terms(torch.tensor([[0., 0.], [1., 0.]]), n, n, p).item() == pytest.approx(0.2) and hybrid.loss_terms(torch.tensor([[1., 0.], [0., 0.]]), n, n, p).item() == 0


def test_loss_is_finite_without_pairs_or_targets():
    n = torch.full((2,), float("nan")); o = torch.ones(2, 2, requires_grad=True); l = hybrid.loss_terms(o, n, n, torch.zeros((0, 2), dtype=torch.long)); l.backward()
    assert torch.isfinite(l) and torch.isfinite(o.grad).all()


def test_pairs_never_cross_cells():
    D = nasa.load(); a, b = D["B0005"], D["B0006"]; off = 24; p = np.concatenate([hybrid.gap_pairs(a["cycle"][:off], a["elig"][:off]), hybrid.gap_pairs(b["cycle"][:off], b["elig"][:off]) + off])
    assert len(p) and all((i < off) == (j < off) for i, j in p)


# --- nothing from the future ------------------------------------------------------------------------------------------
def test_window_ignores_samples_after_the_cutoff():
    t, v, i, T = charge(); a = nasa.window(t, v, i, T); s = np.where((v >= nasa.V0) & (i > .5))[0]; s = s[s > np.where(i > .5)[0][0]][0]; late = t > t[s] + nasa.SPAN; assert late.any()
    b = nasa.window(t, np.where(late, 2.0, v), np.where(late, 0.9, i), np.where(late, 90, T)); assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_later_windows_do_not_change_earlier_inputs():
    d = nasa.load()["B0033"]; n = 60; cut = {k: d[k][:n] if k in ("curves", "hi", "cycle", "soh", "elig", "rul") else d[k] for k in d}
    e = d["elig"][:n]; assert np.array_equal(student.inputs(d)[:n][e], student.inputs(cut)[e])
    D = nasa.load(); P = hybrid.Prep(D, ["B0005", "B0006"]); assert all(torch.equal(x[:n][e], y[e]) for x, y in zip(P(d), P(cut)))


def test_future_capacities_do_not_change_inputs(tmp_path):
    z = dict(np.load(nasa.FILE)); c = z["B0005_capacity"].copy(); c[50:] = 0.1; z["B0005_capacity"] = c; z["B0005_label_ok"] = nasa.label_quality(c); f = tmp_path / "x.npz"; np.savez(f, **z)
    a, b = nasa.load()["B0005"], nasa.load(file=f)["B0005"]; assert np.array_equal(student.inputs(a), student.inputs(b)) and np.array_equal(a["curves"], b["curves"]) and np.array_equal(a["elig"], b["elig"])


def test_estimates_start_at_the_third_window():
    for b, d in nasa.load().items():
        assert not d["elig"][:2].any() and d["elig"][2:].all() and np.isnan(d["soh"][:2]).all() and np.isnan(d["rul"][:2]).all() and len(set(d["cycle"])) == len(d["cycle"]) and (np.diff(d["cycle"]) > 0).all(), b


def test_vehicle_setting_has_no_test_current():
    a, b = nasa.load()["B0033"], nasa.load(lab=True)["B0033"]; assert len(a["cond"]) == 1 and len(b["cond"]) == 2 and student.inputs(a).shape[1] == len(student.NAMES)


# --- held-out cells ---------------------------------------------------------------------------------------------------
def test_recorded_splits_keep_the_test_cell_out():
    files = glob.glob(os.path.join(R, "results", "predictions", nasa.RUN, "nasa_*.json"))
    if not files: pytest.skip("no finished run")
    assert len(files) == len(nasa.CELLS)
    for f in files:
        m = json.load(open(f)); assert m["data_sha256"] == nasa.sha() and len(m["splits"]) == 3
        for s in m["splits"]:
            t = s["test"]; assert t not in s["fit"] + s["validation"] and not set(s["fit"]) & set(s["validation"]) and len(s["fit"]) == 11 and len(s["validation"]) == 3
            assert t not in s["cal_calibration"] + s["cal_fit"] + s["cal_validation"] and not set(s["cal_calibration"]) & set(s["cal_fit"] + s["cal_validation"]) and len(s["cal_calibration"]) == 9
            if s["rul_fit"]: assert t not in s["rul_fit"] + s["rul_validation"] and set(m["known_life_cells"]) - {t} <= set(s["rul_fit"])


def test_test_cell_labels_cannot_affect_training():
    D = nasa.load(); tr, va = ["B0025", "B0029", "B0031"], ["B0028"]; a = hybrid.predict(hybrid.train(D, tr, va, 0, steps=25), D["B0005"])
    D["B0005"] = {**D["B0005"], "soh": D["B0005"]["soh"] * 0 + 9.}; assert np.array_equal(a, hybrid.predict(hybrid.train(D, tr, va, 0, steps=25), D["B0005"]))


# --- released files ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["distilled", "direct"])
def test_c_code_matches_lightgbm(name, tmp_path):
    import ctypes, shutil, subprocess
    import lightgbm as lgb
    from export_c import boundary_inputs
    if not shutil.which("gcc"): pytest.skip("gcc not found")
    c = os.path.join(R, "models", f"student_{name}.c"); so = str(tmp_path / "m.so"); subprocess.run(["gcc", "-O2", "-shared", "-fPIC", c, "-o", so], check=True); f = ctypes.CDLL(so).soh_predict; f.restype = ctypes.c_float; f.argtypes = [ctypes.c_void_p]
    b = lgb.Booster(model_file=os.path.join(R, "models", f"student_{name}.txt")); D = nasa.load(); X = np.concatenate([student.inputs(d)[d["elig"]] for d in D.values()]).astype(np.float32)
    for Z in (X, boundary_inputs(b, X, 3000)): assert np.abs(np.array([f(x.ctypes.data) for x in Z]) - b.predict(Z.astype(float))).max() < 1e-5


def test_inference_rejects_bad_input():
    import infer
    t, v, i, T = charge(); c = [dict(cycle=k, time_s=t, voltage_v=v, current_a=i, temperature_c=T) for k in (1, 2, 3)]
    assert infer.cell(c, 24)["elig"].sum() == 1
    with pytest.raises(ValueError, match="at least 3"): infer.cell(c[:2], 24)
    with pytest.raises(ValueError, match="lacks"): infer.cell([{k: x for k, x in c[0].items() if k != "current_a"}], 24)
    with pytest.raises(ValueError, match="missing values"): infer.cell([{**c[0], "voltage_v": np.where(t > 100, np.nan, v)}], 24)
    with pytest.raises(ValueError, match="ambient"): infer.cell(c, None)
    for bad in (1.5, float("nan"), 0, "3"):
        with pytest.raises((ValueError, TypeError)): infer.cell([{**c[0], "cycle": bad}, *c[1:]], 24)
    with pytest.raises(ValueError, match="increase"): infer.cell([c[0], c[1], {**c[2], "cycle": 2}], 24)


def test_incomplete_charge_is_skipped_and_reported():
    import infer
    t, v, i, T = charge(); f = lambda k, n=None: dict(cycle=k, time_s=t[:n], voltage_v=v[:n], current_a=i[:n], temperature_c=T[:n]); d = infer.cell([f(1), f(2, 100), f(3), f(4)], 24)
    assert d["skipped"] == [2] and d["cycle"].tolist() == [1, 3, 4] and d["elig"].tolist() == [False, False, True]


# --- statistics -------------------------------------------------------------------------------------------------------
def test_rul_is_compared_on_matched_runs(tmp_path):
    import pandas as pd
    sys.path.insert(0, os.path.join(R, "experiments", "benchmark")); import paired_rul as q
    E = pd.DataFrame([dict(setting="scarce", ds="MIT", fold=0, seed=s, cell="a", model=m, rul_ae=v) for s, m, v in [(0, "x", 100.), (1, "x", 10.), (0, "y", np.nan), (1, "y", 20.)]])
    assert len(q.matched(E, "x", "y")) == 1 and q.compare(E, "scarce", "x", "y", ("MIT",))[0]["diff"] == -10      # unmatched means would give +35
    t, _ = q.main(str(tmp_path)); old = pd.read_csv(os.path.join(R, "results", "benchmark", "tables", "rul_paired_cycles.csv")); pd.testing.assert_frame_equal(t.reset_index(drop=True), old, atol=1e-3, rtol=0)
    z = t[(t.setting == "scarce") & (t.comparison == "teacher - lgb_direct") & (t.scope == "All")].iloc[0]; assert z.pairs == 508 and z["diff"] == pytest.approx(z.mean_a - z.mean_b, abs=.4)


def test_recovery_uses_the_same_spans_for_every_series():
    import pandas as pd; m = pd.read_csv(os.path.join(R, "results", "nasa", "healing_matched.csv")); assert m.trend_pairs.nunique() == 1 and m.trend_pairs[0] == 1115


def test_example_output():
    import subprocess; subprocess.run([sys.executable, os.path.join(R, "examples", "predict_one_cell.py")], check=True)


def test_saved_tables_are_reproduced(tmp_path):
    import subprocess, pandas as pd
    subprocess.run([sys.executable, os.path.join(R, "experiments", "analyse_nasa.py"), str(tmp_path)], check=True, capture_output=True); files = list(tmp_path.glob("*.csv")); assert len(files) >= 14
    for f in files: pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(os.path.join(R, "results", "nasa", f.name)), atol=2e-4, rtol=0)

"""The numbers in the paper's tables and main sentences equal the saved results."""
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent; S = (R / "paper" / "manuscript.tex").read_text(encoding="utf-8"); N = R / "results" / "nasa"; B = R / "results" / "benchmark" / "tables"


def rows(label):
    """Cells of every row of the table that carries this label."""
    t = S[S.index("\\label{" + label + "}"):]; t = t[:t.index("\\end{table}")]; return [[c.strip().removesuffix("\\\\").strip() for c in l.split("&")] for l in t.split("\n") if "&" in l]


def has(*t):
    for x in t: assert x in S, x


def test_nasa_table():
    m = pd.read_csv(N / "soh_mae_pp.csv").set_index("model"); q = {r[0]: r[1:] for r in rows("tab:nasa")}
    for k, t in {"lgb_direct": "LightGBM, direct", "hybrid": "Hybrid", "lgb_distilled": "LightGBM, distilled", "huber_charge": "Huber regression", "train_mean": "Training average"}.items():
        v = m.loc[k]; assert q[t] == [f"{v.core4:.2f}", f"{v['mean']:.2f}", f"{v.lo:.2f}--{v.hi:.2f}", f"{v.worst:.2f}"], k
    assert q["Earlier project (discharge data)"][0] == f"{m.loc['previous_huber_discharge'].core4:.2f}"


def test_uncertainty_table():
    a = pd.read_csv(N / "soh_intervals.csv").set_index(["model", "method"]).loc[("hybrid", "MC Dropout")]; c = pd.read_csv(N / "independent_calibration.csv").set_index("model"); q = [r for r in rows("tab:uq") if r[0] != "Method"]; assert len(q) == 3
    for r, v, n in zip(q, [a, c.loc["hybrid"], c.loc["lgb_direct"]], ["11", "4", "4"]): assert r[1:] == [n, f"{100 * v.coverage_cell_mean:.1f}\\%", f"{v.width:.1f}", f"{int(v.runs_ge90)} of {int(v.runs)}"], r
    assert (c.tests_passed == c.runs_ge90).all()


def test_benchmark_table():
    b = pd.read_csv(B / "soh_mae_pp.csv").set_index(["setting", "model"]); q = [r for r in rows("tab:bench") if r[0] != "Labelled cells"]; ks = [(s, m) for s in ("scarce", "full") for m in ("lgb_direct", "lgb_distilled", "teacher")]; assert len(q) == 6
    for r, k in zip(q, ks): assert r[2:] == [f"{b.loc[k][c]:.2f}" for c in ("XJTU", "TJU", "MIT", "HUST", "mean")], k
    p = pd.read_csv(B / "soh_paired_pp.csv").set_index(["setting", "comparison", "scope"]).loc[("scarce", "lgb_distilled - lgb_direct", "All")]; has(f"\\ci{{{p.lo:.2f}}}{{{p.hi:.2f}}}"); assert round(-100 * p["diff"] / b.loc[("scarce", "lgb_direct")]["mean"]) == 15


def test_nasa_differences():
    p = pd.read_csv(N / "soh_paired_pp.csv").set_index("comparison")
    for k in ("hybrid - lgb_direct", "lgb_distilled - lgb_direct", "hybrid:no_physics_inputs - hybrid", "hybrid:no_physics_loss - hybrid"): v = p.loc[k]; has(f"\\ci{{{v.lo:.2f}}}{{{v.hi:.2f}}}", f"{abs(v['diff']):.2f}" + ("$" if v['diff'] < 0 else "") + "\\pp")
    assert (p[p.role == "ablation"].lo < 0).all() and (p[p.role == "ablation"].hi > 0).all() and all(p.loc[f"hybrid:{x} - hybrid"]["diff"] < 0 for x in ("no_cnn", "no_bilstm", "no_transformer"))
    d, h = p.loc["lgb_distilled - lgb_direct"], p.loc["hybrid - lgb_direct"]; has(f"${d.lo_adj:.3f}$ to {d.hi_adj:.2f}\\pp", f"${h.lo_adj:.2f}$ to {h.hi_adj:.2f}\\pp")


def test_recovery():
    m = pd.read_csv(N / "healing_matched.csv").set_index("series").trend; has(f"rose in {100 * m.hybrid:.1f}\\% of cases with the penalties and {100 * m['hybrid:no_physics_loss']:.1f}\\% without", f"itself rose in {100 * m.measured:.1f}\\%", f"gave {100 * m.lgb_direct:.1f}\\%")
    v = pd.read_csv(N / "healing_paired.csv").set_index("spans").loc["matched spans"]; has(f"difference {100 * v['diff']:.1f} percentage points, \\ci{{{100 * v.lo:.1f}}}{{{100 * v.hi:.1f}}}")


def test_rul():
    z = pd.read_csv(N / "rul_mae_cycles.csv").set_index("model"); c = pd.read_csv(N / "rul_valid_capacity_only.csv").set_index("model")["mean"]
    has(f"was {z['mean'].rul_lgb:.1f} cycles for LightGBM and {z['mean'].hybrid_rul:.1f} for the hybrid", f"gave {z['mean'].rul_countdown:.1f}.", f"the truth {100 * z.within30_cell_mean.hybrid_rul:.1f}\\% of the time and LightGBM {100 * z.within30_cell_mean.rul_lgb:.1f}\\%", f"gives {c.hybrid_rul:.1f} cycles for the hybrid and {c.rul_lgb:.1f} for LightGBM")
    p = pd.read_csv(B / "rul_paired_cycles.csv").set_index(["setting", "comparison", "scope"]); v, f = p.loc[("scarce", "teacher - lgb_direct", "All")], p.loc[("full", "teacher - lgb_direct", "All")]
    has(f"{v.mean_a:.0f} against {v.mean_b:.0f} cycles (difference ${v['diff']:.0f}$, \\ci{{{v.lo:.0f}}}{{{v.hi:.0f}}})", f"(${f['diff']:.0f}$ cycles, \\ci{{{f.lo:.0f}}}{{{f.hi:.0f}}})", f"This leaves {int(v.pairs)} of")


def test_size():
    e = pd.read_csv(N / "embedded_size.csv").set_index("model").cortex_m4_flash_bytes / 1000; has(f"takes {e.distilled:.0f}\\,kB and the direct one {e.direct:.0f}\\,kB")

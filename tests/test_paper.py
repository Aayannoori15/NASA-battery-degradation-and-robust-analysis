"""The numbers in the paper's tables and main sentences equal the saved results."""
import re
from pathlib import Path
import pandas as pd, pytest
R = Path(__file__).resolve().parent.parent; S = (R / "paper" / "manuscript.tex").read_text(encoding="utf-8"); N = R / "results" / "nasa"; B = R / "results" / "benchmark" / "tables"


def rows(label):
    """Cells of every row of the table that carries this label."""
    t = S[S.index("\\label{" + label + "}"):]; t = t[:t.index("\\end{table}")]; return [[c.strip().removesuffix("\\\\").strip() for c in l.split("&")] for l in t.split("\n") if "&" in l]


def test_nasa_table():
    m = pd.read_csv(N / "soh_mae_pp.csv").set_index("model"); q = {r[0]: r[1:] for r in rows("tab:nasa")}
    for k, t in dict(hybrid="Hybrid CNN--BiLSTM--Transformer", lgb_direct="LightGBM, direct", lgb_distilled="LightGBM, distilled from hybrid", lgb_selftrain="LightGBM, self-trained", huber_charge="Huber regression, charging indicators", ridge_charge="Ridge regression, charging time and charge", train_mean="Training mean").items():
        v = m.loc[k]; assert q[t] == [f"{v.core4:.2f}", f"{v['mean']:.2f}", f"{v.lo:.2f}--{v.hi:.2f}", f"{v.worst:.2f}"], k


def test_interval_table():
    a = pd.read_csv(N / "soh_intervals.csv").set_index(["model", "method"]); c = pd.read_csv(N / "independent_calibration.csv").set_index("model"); q = [r for r in rows("tab:uq") if r[0] != "Method"]
    want = [a.loc[k] for k in [("hybrid", "MC Dropout"), ("hybrid", "cross-validated, pooled cycles"), ("hybrid", "cross-validated, by cell"), ("lgb_distilled", "cross-validated, by cell"), ("lgb_direct", "cross-validated, by cell")]] + [c.loc["hybrid"], c.loc["lgb_direct"]]; assert len(q) == len(want)
    for r, v in zip(q, want): assert r[1:] == [f"{100 * v.coverage_cell_mean:.0f}\\%", f"{100 * v.coverage_pooled:.0f}\\%", f"{100 * v.cells_ge90:.0f}\\%", f"{v.width:.1f}"], r


def test_benchmark_table():
    b = pd.read_csv(B / "soh_mae_pp.csv").set_index(["setting", "model"]); q = [r for r in rows("tab:bench") if r[0] != "Labels"]; ks = [(s, m) for s in ("scarce", "full") for m in ("teacher", "lgb_distilled", "lgb_selftrain", "lgb_direct")]; assert len(q) == 8
    for r, k in zip(q, ks): assert r[2:] == [f"{b.loc[k][c]:.2f}" for c in ("XJTU", "TJU", "MIT", "HUST", "mean")], k


def test_paired_intervals_in_text():
    p = pd.read_csv(N / "soh_paired_pp.csv").set_index("comparison"); l = pd.read_csv(N / "laboratory_paired_pp.csv").set_index("comparison"); f = lambda v: f"\\ci{{{v:.2f}}}"
    for v in [p.loc[k] for k in ("hybrid - lgb_direct", "lgb_distilled - lgb_direct", "lgb_selftrain - lgb_direct", *[f"hybrid:{x} - hybrid" for x in ("no_cnn", "no_bilstm", "no_transformer", "no_physics_inputs", "no_physics_loss")])] + [l.loc["lab:hybrid - lab:lgb_direct"], l.loc["lab:lgb_distilled - lab:lgb_direct"]]:
        assert f"\\ci{{{v.lo:.2f}}}{{{v.hi:.2f}}}" in S and f"{abs(v['diff']):.2f}" in S, v.name


def test_data_table_and_rul():
    z = pd.read_csv(N / "rul_mae_cycles.csv").set_index("model")["mean"]; assert f"averaged {z.rul_lgb:.1f} cycles for LightGBM, {z.hybrid_rul:.1f} for the hybrid and {z.rul_countdown:.1f} for the countdown" in S
    e = pd.read_csv(N / "embedded_size.csv").set_index("model"); assert f"has {e.trees.distilled} trees and compiles to {e.cortex_m4_flash_bytes.distilled / 1000:.0f}\\,kB" in S and f"has {e.trees.direct} trees and compiles to {e.cortex_m4_flash_bytes.direct / 1000:.0f}\\,kB" in S and e.max_diff_at_thresholds_pp.max() < .001

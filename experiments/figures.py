"""Draw the paper's figures. python experiments/figures.py [FIGURES_FOLDER [NASA_TABLES_FOLDER [NASA_PREDICTIONS_FOLDER]]]
Uses the runs named in src/nasa.py and benchmark/errors.py. Stops if tables and predictions come from different runs.
Each PNG stores its run in the metadata field "Source"; sources.json lists the same."""
import json, os, sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "benchmark")]; import nasa_run, errors
R = os.path.join(H, ".."); d = [f"{R}/paper/figures", f"{R}/results/nasa", nasa_run.FOLDER]; F, N, P = (x + "/" for x in sys.argv[1:4] + d[len(sys.argv) - 1:]); B = f"{R}/results/benchmark/tables/"; os.makedirs(F, exist_ok=True)
A, REC = nasa_run.load(P); nasa_run.check_tables(N, REC); BREC = errors.check_tables(B); SRC = {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, ORANGE, GREY, GREEN = "#0B5FA5", "#C8501E", "#6B6B6B", "#2A8A6A"; CORE = ["B0005", "B0006", "B0007", "B0018"]
def done(f, n, src="none (diagram)"): SRC[n] = src; f.savefig(F + n + ".png", metadata={"Source": json.dumps(src)})
def letter(a, s, x=-.12): a.text(x, 1.04, s, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="right")

# Fig 1: the system
f, a = plt.subplots(figsize=(7.2, 3.5)); f.subplots_adjust(0, 0, 1, 1); a.axis("off"); a.set(xlim=(-1, 101), ylim=(0, 50))
def box(x, y, w, h, t, c, fc): a.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=c, lw=1.2)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(x0, y0, x1, y1, c, ls="-"): a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, ls=ls))
a.text(0, 47.5, "In the cloud: large hybrid network", color=BLUE, fontweight="bold"); a.text(0, 14.5, "In the vehicle: small LightGBM model", color=ORANGE, fontweight="bold")
box(0, 34, 19, 10.5, "Charging curves\n(50 minutes\nfrom 3.8 V)", BLUE, "#EAF2F9"); box(0, 20, 19, 10.5, "Health indicators\nresistance, charge\ntime, heat stress", GREEN, "#E9F4F0")
for x, w, t in [(24, 13, "CNN\ncurve shape"), (42, 14, "BiLSTM\nrecent trend"), (61, 15, "Transformer\nlong history")]: box(x, 34, w, 10.5, t, BLUE, "#EAF2F9")
box(81, 34, 19, 10.5, "SOH and RUL", BLUE, "#EAF2F9"); box(42, 20, 34, 8.5, "Physics penalties: SOH should not rise;\nRUL should fall by one per cycle", GREEN, "#E9F4F0")
for x0, x1 in [(19, 24), (37, 42), (56, 61), (76, 81)]: arr(x0, 39.2, x1, 39.2, BLUE)
a.plot([19, 39.5], [25.2, 25.2], color=GREEN, lw=1.2); arr(39.5, 25.2, 39.5, 38.6, GREEN); arr(68.5, 28.5, 68.5, 34, GREEN)
box(0, 2, 19, 9.5, "Same health\nindicators", ORANGE, "#FBEFE9"); box(37, 2, 34, 9.5, "LightGBM (C code)", ORANGE, "#FBEFE9"); box(81, 2, 19, 9.5, "SOH", ORANGE, "#FBEFE9")
arr(19, 6.7, 37, 6.7, ORANGE); arr(71, 6.7, 81, 6.7, ORANGE); a.plot([90.5, 90.5], [34, 16], color=BLUE, lw=1.2, ls="--"); a.plot([90.5, 54], [16, 16], color=BLUE, lw=1.2, ls="--"); arr(54, 16.2, 54, 11.5, BLUE); a.text(89, 17, "estimates used for training only", ha="right", fontsize=8, color=BLUE); done(f, "fig1_system")

# Fig 2: error by cell, and paired differences
m = pd.read_csv(N + "soh_mae_pp.csv").set_index("model"); p = pd.read_csv(N + "soh_paired_pp.csv").set_index("comparison"); cells = [c for c in m.columns if c.startswith("B00")]
f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.0), width_ratios=[1.15, 1]); y = np.arange(len(cells))[::-1]
for (k, n, c, s), o in zip([("hybrid", "Hybrid", BLUE, "o"), ("lgb_direct", "LightGBM, direct", ORANGE, "s"), ("lgb_distilled", "LightGBM, distilled", GREY, "^"), ("previous_huber_discharge", "Earlier project", "k", "x")], [.24, .08, -.08, -.24]):
    a.plot(m.loc[k, cells].astype(float), y + o, s, color=c, ms=4.5, label=n, mfc="none" if s == "^" else c)
a.axhline(y[3] - .5, color="#BBBBBB", lw=.8); a.set_yticks(y, cells); a.set_xlabel("SOH error on unseen cell (pp)"); a.set_xlim(0, np.ceil(np.nanmax(m.loc[["hybrid", "lgb_direct", "lgb_distilled"], cells].to_numpy(float)) + .5)); f.legend(*a.get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(.5, .98), handletextpad=.2); letter(a, "a")
Q = [("hybrid - lgb_direct", "Hybrid"), ("lgb_distilled - lgb_direct", "Distilled"), None, ("hybrid:no_cnn - hybrid", "No CNN"), ("hybrid:no_bilstm - hybrid", "No BiLSTM"), ("hybrid:no_transformer - hybrid", "No Transformer"), ("hybrid:no_physics_inputs - hybrid", "No health indicators"), ("hybrid:no_physics_loss - hybrid", "No physics penalty")]
yy = np.arange(len(Q))[::-1]; tk = []
for v, q in zip(yy, Q):
    if q is None: continue
    r = p.loc[q[0]]; c = BLUE if v > 5.5 else GREEN; b.errorbar(r["diff"], v, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", color=c, ms=4.5, lw=1.3); tk.append((v, q[1]))
b.set_yticks(*zip(*tk)); b.plot([0, 0], [-.7, 3.9 + .4], color="k", lw=.8); b.plot([0, 0], [5.7, 7.3], color="k", lw=.8); b.set_ylim(-.7, 8.1); b.set_xlabel("Change in SOH error (pp); left is better"); b.text(-1, 7.6, "Compared with direct LightGBM", color=BLUE, fontsize=8); b.text(-1, 4.6, "Compared with the full hybrid", color=GREEN, fontsize=8); b.set_xlim(-1.05, 2); letter(b, "b", -.42); f.tight_layout(); done(f, "fig2_nasa", REC)

# Fig 3: trajectories and RUL
f = plt.figure(figsize=(7.2, 4.1)); gs = f.add_gridspec(2, 20); ax = [[], []]
for i, n in enumerate((4, 5)):
    for j in range(n): ax[i].append(f.add_subplot(gs[i, j * 20 // n:(j + 1) * 20 // n], sharey=ax[i][0] if j else None)); ax[i][j].tick_params(labelleft=j == 0)
for j, c in enumerate(CORE):
    g = A[A.cell == c].groupby(["model", "cycle"])[["soh", "pred", "rul", "rul_pred"]].mean(); a = ax[0][j]; h = g.loc["hybrid"]
    a.plot(h.index, 100 * h.soh, color="k", lw=1, label="Measured"); a.plot(h.index, 100 * h.pred, color=BLUE, lw=1.4, label="Hybrid"); a.plot(h.index, 100 * g.loc["lgb_direct"].pred, color=ORANGE, lw=1.1, ls="--", label="LightGBM, direct"); a.set_title(c); a.set_xlabel("Cycle")
for j, c in enumerate(["B0005", "B0006", "B0018", "B0033", "B0034"]):
    g = A[(A.cell == c) & A.rul.notna()].groupby(["model", "cycle"])[["rul", "rul_pred"]].mean(); a = ax[1][j]; h = g.loc["hybrid_rul"]
    a.fill_between(h.index, h.rul - 30, h.rul + 30, color="#DDDDDD", lw=0, label="±30 cycles"); a.plot(h.index, h.rul, color="k", lw=1); a.plot(h.index, h.rul_pred, color=BLUE, lw=1.4); a.plot(h.index, g.loc["rul_lgb"].rul_pred, color=ORANGE, lw=1.1, ls="--"); a.set_title(c); a.set_xlabel("Cycle")
ax[0][0].set_ylabel("SOH (%)"); ax[1][0].set_ylabel("RUL (cycles)"); h1, l1 = ax[0][0].get_legend_handles_labels(); h2, l2 = ax[1][0].get_legend_handles_labels(); f.legend(h1 + h2, l1 + l2, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.05)); letter(ax[0][0], "a", -.32); letter(ax[1][0], "b", -.32); f.tight_layout(); done(f, "fig3_trajectories", REC)

# Fig 4: benchmark, labelled cells
s = pd.read_csv(B + "soh_mae_pp.csv").set_index(["setting", "model"])["mean"]; b = pd.read_csv(B + "budget_pp.csv"); b = b[b.scope == "All"].set_index("labelled"); f, a = plt.subplots(figsize=(3.5, 2.7))
for k, n, c, mk, ls in [("teacher", "Hybrid", BLUE, "o", "-"), ("lgb_direct", "LightGBM, direct", ORANGE, "s", "--"), ("lgb_distilled", "LightGBM, distilled", GREY, "^", ":")]: a.plot(range(4), [s["scarce", k], b.loc[16, k], b.loc[32, k], s["full", k]], mk, ls=ls, color=c, ms=4.5, label=n)
a.set_xticks(range(4), ["8", "16", "32", "All"]); a.set_xlabel("Labelled cells per dataset"); a.set_ylabel("SOH error on unseen cells (pp)"); a.set_ylim(0, 2); a.legend(loc="lower left"); f.tight_layout(); done(f, "fig4_labels", BREC); json.dump(SRC, open(F + "sources.json", "w"), indent=1)

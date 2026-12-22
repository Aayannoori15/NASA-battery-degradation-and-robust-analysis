"""Draw the paper's figures from tables/ and predictions/. python figures.py"""
import os
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); T = f"{H}/../tables/"; P = f"{H}/../predictions/"; F = f"{H}/../paper/figures/"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
D = ["XJTU", "TJU", "MIT", "HUST"]; BLUE, ORANGE, GREY, GREEN = "#0B5FA5", "#C8501E", "#6B6B6B", "#2A8A6A"; FIGS = {}


def done(f, n): f.savefig(F + n + ".png"); FIGS[n] = f


def top_legend(f, a, n, y=1.1):
    h, l = a.get_legend_handles_labels(); f.legend(h, l, ncol=n, loc="upper center", bbox_to_anchor=(.5, y))


# Fig 1: study design
f, a = plt.subplots(figsize=(7.2, 3.1)); a.axis("off"); a.set(xlim=(0, 100), ylim=(0, 46))
def box(x, y, w, h, t, c, fc="white"):
    a.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=c, lw=1.2)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(x0, y0, x1, y1, c=GREY, ls="-"): a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, ls=ls))
a.text(0, 43, "Teacher (off-board)", color=BLUE, fontweight="bold"); a.text(0, 17.5, "Student (on-board)", color=ORANGE, fontweight="bold")
for x, w, t in [(0, 19, "Past 120 cycles,\n16 features each"), (23, 13, "1D-CNN"), (40, 13, "BiLSTM"), (57, 15, "Transformer\nencoder"), (76, 13, "SOH, RUL")]: box(x, 30, w, 10, t, BLUE, "#EAF2F9")
for x0, x1 in [(19, 23), (36, 40), (53, 57), (72, 76)]: arr(x0, 35, x1, 35, BLUE)
box(18, 20, 47, 6.5, "Physics terms, also applied to unlabelled cells", GREY); arr(58, 26.5, 62, 30, GREY)
for x, w, t in [(0, 19, "Same history as\n68 inputs"), (38, 32, "LightGBM, up to 300 trees"), (76, 13, "SOH")]: box(x, 5, w, 10, t, ORANGE, "#FBEFE9")
arr(19, 10, 38, 10, ORANGE); arr(70, 10, 76, 10, ORANGE); arr(82, 30, 67, 15.3, BLUE, "--"); a.text(77.5, 21, "teacher labels for\nunlabelled cells", fontsize=8, color=BLUE)
a.text(22, 11.3, "true labels", fontsize=8, color=ORANGE); done(f, "fig1_design")

# Fig 2: paired differences
q = pd.read_csv(T + "soh_paired_pp.csv"); f, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
C = [("lgb_distilled - lgb_direct", "Distilled LightGBM", BLUE, "o"), ("lgb_selftrain - lgb_direct", "Self-trained LightGBM (control)", GREY, "s"), ("teacher - lgb_direct", "Teacher", ORANGE, "^")]
for a, s, t in zip(ax, ["scarce", "full"], ["8 labelled cells", "All training cells labelled"]):
    for j, (c, n, col, m) in enumerate(C):
        g = q[(q.setting == s) & (q.comparison == c)].set_index("scope").loc[["All"] + D]; y = np.arange(5)[::-1] - (j - 1) * .22
        a.errorbar(g["diff"], y, xerr=[g["diff"] - g.lo, g.hi - g["diff"]], fmt=m, color=col, ms=4.5, lw=1.2, label=n)
    a.axvline(0, color="k", lw=.8); a.axhline(3.5, color="#CCCCCC", lw=.8); a.set_title(t); a.set_xlabel("Error minus direct LightGBM (pp)")
ax[0].set_yticks(np.arange(5)[::-1], ["All four"] + D); top_legend(f, ax[0], 3, 1.08); f.tight_layout(); done(f, "fig2_paired")

# Fig 3: label budget
b = pd.concat([pd.read_csv(f"{P}budget_{d}.csv") for d in D]); b8 = pd.read_csv(T + "soh_mae_pp.csv"); f, ax = plt.subplots(1, 4, figsize=(7.2, 2.4))
M = [("lgb_direct", "Direct LightGBM", ORANGE, "s", "--"), ("lgb_distilled", "Distilled LightGBM", BLUE, "o", "-"), ("teacher", "Teacher", GREY, "^", ":")]
for a, d in zip(ax, D):
    for m, n, c, k, ls in M:
        v = [b8[(b8.setting == "scarce") & (b8.model == m)][d].iloc[0]] + [b[(b.ds == d) & (b.labelled == x) & (b.model == m)].groupby("cell").ae.mean().mean() for x in (16, 32)]
        a.plot([0, 1, 2], v, color=c, marker=k, ls=ls, ms=4, lw=1.3, label=n)
    a.set_xticks([0, 1, 2], ["8", "16", "32"]); a.set_title(d); a.set_ylim(0, a.get_ylim()[1] * 1.05); a.set_xlim(-.2, 2.2)
ax[0].set_ylabel("SOH error (pp)"); top_legend(f, ax[0], 3); f.supxlabel("Labelled cells", fontsize=9, y=.04); f.tight_layout(); done(f, "fig3_budget")

# Fig 4: ablation
q = pd.read_csv(T + "ablation_pp.csv"); f, ax = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
V = {"no_cnn": "Without CNN", "no_bilstm": "Without BiLSTM", "no_transformer": "Without Transformer", "no_physics": "Without physics terms", "cnn_gru": "CNN-GRU instead"}; y = np.arange(5)[::-1]
for a, s, t in zip(ax, ["scarce", "full"], ["8 labelled cells", "All training cells labelled"]):
    g = q[q.setting == s].set_index("variant").loc[list(V)]
    a.errorbar(g["diff"], y, xerr=[g["diff"] - g.lo, g.hi - g["diff"]], fmt="o", color=BLUE, ms=4.5, lw=1.2); a.axvline(0, color="k", lw=.8); a.set_title(t); a.set_xlabel("Error minus complete teacher (pp)")
ax[0].set_yticks(y, list(V.values())); f.tight_layout(); done(f, "fig4_ablation")

# Fig 5: NASA
f, ax = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True); n0, n1 = pd.read_csv(P + "pred_NASA.csv.gz"), pd.read_csv(P + "pred_NASA_nocurrent.csv.gz")
g = lambda n, m, c: n[(n.cell == c) & (n.model == m)].groupby("cycle")[["soh", "pred"]].mean() * 100
for a, c in zip(ax, ["B0005", "B0006", "B0007", "B0018"]):
    a.plot(g(n0, "teacher", c).soh, color="k", lw=1.4, label="Measured"); a.plot(g(n0, "teacher", c).pred, color=ORANGE, lw=1.2, ls="--", label="Teacher, measured current")
    a.plot(g(n1, "teacher", c).pred, color=GREEN, lw=1.2, ls="-.", label="Teacher, nominal current"); a.plot(g(n0, "lgb_direct", c).pred, color=BLUE, lw=1.2, ls=":", label="Direct LightGBM"); a.set_title(c)
ax[0].set_ylabel("SOH (%)"); top_legend(f, ax[0], 4); f.supxlabel("Discharge cycle", fontsize=9, y=.04); f.tight_layout(); done(f, "fig5_nasa")

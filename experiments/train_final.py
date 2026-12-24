"""Train the released models on all 15 NASA cells: hybrid (cloud) and distilled LightGBM (embedded, exported to C).
Their accuracy on new cells is the leave-one-cell-out result, not anything measured here."""
import os, sys
import numpy as np, pandas as pd, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "src")); O = os.path.join(H, "..", "models"); os.makedirs(O, exist_ok=True)
import nasa, hybrid, student
from export_c import export
torch.set_num_threads(1); D = nasa.load(); c = list(np.random.default_rng(0).permutation(nasa.CELLS)); va, tr = c[:3], c[3:]; soft = {}
T = hybrid.train(D, tr, va, 0); torch.save(dict(state=T.state_dict(), mu=float(T.mu), sd=float(T.sd), scaling={k: v.tolist() for k, v in vars(T.prep).items()}, train=[str(x) for x in tr], validation=[str(x) for x in va]), f"{O}/hybrid_cloud.pt")
for a, b in [(tr[::2], tr[1::2]), (tr[1::2], tr[::2])]:
    To = hybrid.train(D, a, va, 50)
    for x in b: soft[x] = .5 * D[x]["soh"] + .5 * hybrid.predict(To, D[x])[0, :, 0]
S = student.fit(D, tr, va, 0, soft); S.save_model(f"{O}/student_embedded.txt"); X = np.concatenate([student.inputs(D[b]) for b in nasa.CELLS])
names = nasa.HI + [n + "_change" for n in nasa.HI] + [n + "_mean10" for n in nasa.HI] + ["ambient_c", "test_current_a", "cycle"]; assert len(names) == X.shape[1]
open(f"{O}/student_inputs.txt", "w").write("\n".join(names) + "\n"); r = export(S, f"{O}/student_embedded.c", X)
r["hybrid_parameters"] = sum(p.numel() for p in T.parameters()) - sum(p.numel() for p in T.flat.parameters()); pd.DataFrame([r]).to_csv(f"{H}/../results/nasa/embedded_size.csv", index=False); print(r)

"""Train the released models: 12 NASA cells fit them and 3 select the checkpoint, so all 15 cells shaped them.
Their accuracy on new cells is the leave-one-cell-out result, not anything measured here."""
import json, os, sys
import numpy as np, pandas as pd, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "src")); O = os.path.join(H, "..", "models"); os.makedirs(O, exist_ok=True)
import nasa, hybrid, student
from export_c import export
torch.set_num_threads(1); D = nasa.load(); fin = np.isfinite; known = [b for b in nasa.CELLS if fin(D[b]["rul"]).any()]
# Cells with a known end of life all go into fitting, because the released network also estimates RUL.
pick = [str(b) for b in np.random.default_rng(0).permutation(nasa.CELLS)]; va = [b for b in pick if b not in known][:3]; tr = [b for b in pick if b not in va]; soft = {}
T = hybrid.train(D, tr, va, 0); sc = {k: np.asarray(v) for k, v in vars(T.prep).items()}
torch.save(dict(state=T.state_dict(), mu=float(T.mu), sd=float(T.sd), n_hi=2 * len(nasa.HI), n_cond=2, scaling={k: v.tolist() for k, v in sc.items()}, dtypes={k: str(v.dtype) for k, v in sc.items()}), f"{O}/hybrid_cloud.pt")
for a, b in [(tr[::2], tr[1::2]), (tr[1::2], tr[::2])]:
    To = hybrid.train(D, a, va, 50)
    for x in b: soft[x] = .5 * D[x]["soh"] + .5 * hybrid.predict(To, D[x])[0, :, 0]
X = np.concatenate([student.inputs(D[b])[D[b]["elig"]] for b in nasa.CELLS]); assert X.shape[1] == len(student.NAMES); open(f"{O}/student_inputs.txt", "w").write("\n".join(student.NAMES) + "\n"); r = []
for n, t, y in [("distilled", "LightGBM distilled from the hybrid", soft), ("direct", "LightGBM trained directly", None)]:
    S = student.fit(D, tr, va, 0, y); S.save_model(f"{O}/student_{n}.txt"); r.append(dict(model=n, **export(S, f"{O}/student_{n}.c", X, t)))
r = pd.DataFrame(r); r["hybrid_parameters"] = sum(p.numel() for p in T.parameters()) - sum(p.numel() for p in T.flat.parameters()); r.to_csv(f"{H}/../results/nasa/embedded_size.csv", index=False); print(r.T)
json.dump(dict(data_sha256=nasa.sha(), fit=tr, checkpoint_selection=va, seed=0, rul_cells=known), open(f"{O}/training_record.json", "w"), indent=1)

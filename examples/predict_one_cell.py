"""Estimate the health of one cell from its first charges. python examples/predict_one_cell.py
Input columns: cycle, time_s (s), voltage_v (V), current_a (A, charging positive), temperature_c (deg C)."""
import json, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "src"))
import infer

d = pd.read_csv(R / "examples" / "b0005_first_charges.csv"); charges = [dict(cycle=c, **{k: g[k].to_numpy() for k in d.columns[1:]}) for c, g in d.groupby("cycle")]
out = infer.predict(charges, ambient_c=24, net=infer.load_hybrid(R / "models" / "hybrid_cloud.pt"), booster=lgb.Booster(model_file=str(R / "models" / "student_distilled.txt")))
f = R / "examples" / "expected_output.json"
if "--write" in sys.argv: f.write_text(json.dumps(out, indent=1) + "\n")
print(pd.DataFrame(out).round(4).to_string(index=False)); want = json.loads(f.read_text()); assert all(np.allclose(out[k], want[k], atol=5e-4 if "soh" in k else .5) for k in want), "output differs from expected_output.json"; print("Matches expected_output.json. B0005 trained these models, so this checks the software and not the accuracy.")

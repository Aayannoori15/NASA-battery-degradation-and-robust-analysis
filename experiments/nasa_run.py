"""Load one complete NASA run and say exactly where it came from. Used by the analysis and by the figures."""
import hashlib, json, os, sys
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(H, "..", "src"); sys.path.insert(0, S); import nasa
FOLDER = os.path.join(H, "..", "results", "predictions", nasa.RUN)      # nasa.RUN is the only place that names the current run
sha = lambda *paths: hashlib.sha256(b"".join(open(p, "rb").read().replace(b"\r\n", b"\n") for p in paths)).hexdigest()


def load(folder=FOLDER):
    """Predictions of all 15 cells and a record of the run. Stops if a file is missing or comes from other data, code or cells."""
    code = sha(*(os.path.join(S, x) for x in ("nasa.py", "hybrid.py", "student.py")), os.path.join(H, "run_nasa.py")); data = nasa.sha(); T, files = [], []
    for c in nasa.CELLS:
        f = [os.path.join(folder, n) for n in (f"nasa_{c}.json", f"nasa_{c}.csv", f"calibration_{c}.csv")]; lost = [x for x in f if not os.path.exists(x)]
        if lost: raise FileNotFoundError(f"incomplete run, missing {lost}")
        m = json.load(open(f[0])); t = pd.read_csv(f[1])
        if m["data_sha256"] != data or m["code_sha256"] != code: raise ValueError(f"{f[0]}: made from other data or training code")
        if sorted(s["seed"] for s in m["splits"]) != [0, 1, 2] or {s["test"] for s in m["splits"]} != {c} or set(t.cell) != {c} or set(t.seed) != {0, 1, 2}: raise ValueError(f"{f[1]}: wrong cell or seeds")
        T.append(t); files += f[1:]
    return pd.concat(T, ignore_index=True), dict(run=os.path.basename(os.path.abspath(folder)), data_sha256=data, code_sha256=code, predictions_sha256=sha(*files))


def check_tables(tables, record):
    """The tables must have been made from exactly these predictions."""
    f = os.path.join(tables, "run.json"); old = json.load(open(f)) if os.path.exists(f) else None
    if old != record: raise ValueError(f"{tables}: tables come from {old and old['run']}, predictions from {record['run']}. Run analyse_nasa.py again")

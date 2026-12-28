"""Benchmark run records, and the error of every dataset, setting, fold, seed, cell and model.
RUN names the current benchmark run. Set a new name before retraining; training, analysis and figures all read it here."""
import glob, gzip, hashlib, json, os
import pandas as pd
RUN = "run1"
H = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(H, "..", "..", "results", "benchmark"); FOLDER = os.path.join(BASE, "predictions", RUN); NAME = "per_cell_errors.csv.gz"
DATASETS = ["XJTU", "TJU", "MIT", "HUST"]; KEY = ["ds", "setting", "fold", "seed", "cell", "model"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
text = lambda *paths: hashlib.sha256(b"".join(open(p, "rb").read().replace(b"\r\n", b"\n") for p in paths)).hexdigest()


def output(name):
    """Path for a new prediction file. A run that has been analysed is closed."""
    if os.path.exists(f"{FOLDER}/errors.json"): raise SystemExit(f"Benchmark run '{RUN}' is finished. Set a new RUN name in errors.py")
    os.makedirs(FOLDER, exist_ok=True); return f"{FOLDER}/{name}"


def stamp(path, script, run=RUN):
    """Record the run, the content and the training code of a prediction file."""
    json.dump(dict(run=run, sha256=sha(path), code_sha256=text(f"{H}/common.py", os.path.abspath(script))), open(path + ".json", "w"), indent=1)


def check(paths, run=RUN):
    """Every file must exist, be unchanged and belong to this run; files of one script must share their code."""
    r = {}
    for p in paths:
        if not os.path.exists(p) or not os.path.exists(p + ".json"): raise FileNotFoundError(f"{p} or its .json record is missing: train it under RUN '{run}'")
        m = json.load(open(p + ".json"))
        if m["run"] != run or m["sha256"] != sha(p): raise ValueError(f"{p}: changed, or from run '{m['run']}' instead of '{run}'")
        r[os.path.basename(p)] = m
    if len({m["code_sha256"] for m in r.values()}) > 1: raise ValueError("files come from different versions of the training code")
    return {n: m["sha256"] for n, m in r.items()}


def export(folder=FOLDER, run=RUN):
    """Read the 12 main prediction files, write one error per KEY (missing RUL stays missing) and return (predictions, path of the error file)."""
    f = {(d, s): f"{folder}/pred_{d}_{s}.csv.gz" for d in DATASETS for s in range(3)}; used = check(f.values(), run)
    A = pd.concat([pd.read_csv(p).assign(ds=d, seed=s) for (d, s), p in f.items()], ignore_index=True); t = A[A.role == "test"]
    E = t.assign(ae_pp=100 * (t.pred - t.soh).abs(), rul_ae=(t.pred_rul - t.rul).abs()).groupby(KEY)[["ae_pp", "rul_ae"]].mean().reset_index(); p = f"{folder}/{NAME}"
    with open(p, "wb") as o, gzip.GzipFile("", "wb", mtime=0, fileobj=o) as z: z.write(E.to_csv(index=False, float_format="%.4f", lineterminator="\n").encode())
    json.dump(dict(run=run, errors_sha256=sha(p), predictions_sha256=used), open(f"{folder}/errors.json", "w"), indent=1); return A, p


def load(path=f"{FOLDER}/{NAME}", run=RUN):
    """The error file, only if it belongs to this run and to the prediction files beside it. Returns (errors, record)."""
    d = os.path.dirname(os.path.abspath(path)); m = json.load(open(f"{d}/errors.json"))
    if m["run"] != run or m["errors_sha256"] != sha(path): raise ValueError(f"{path}: changed, or from run '{m['run']}' instead of '{run}'")
    now = {os.path.basename(p): sha(p) for p in glob.glob(f"{d}/pred_*_[0-9].csv.gz")}
    if now and now != m["predictions_sha256"]: raise ValueError(f"{path}: older than the predictions beside it. Run analyse.py again")
    return pd.read_csv(path), dict(run=m["run"], errors_sha256=m["errors_sha256"])


def check_tables(tables, path=f"{FOLDER}/{NAME}", run=RUN):
    """The tables must have been made from this error file."""
    _, r = load(path, run); f = f"{tables}/run.json"; old = json.load(open(f)) if os.path.exists(f) else None
    if old != r: raise ValueError(f"{tables}: tables do not come from run '{run}'. Run analyse.py again")
    return r

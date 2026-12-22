"""Export the distilled students to C, check them, and measure Cortex-M4F code size.
Needs: gcc, pip packages ziglang and pyelftools. Size only: nothing here was run on a board."""
import ctypes, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd, lightgbm as lgb
from elftools.elf.elffile import ELFFile
DATASETS = ["XJTU", "TJU", "MIT", "HUST"]
H = os.path.dirname(os.path.abspath(__file__)); rows = []; os.makedirs(f"{H}/../embedded", exist_ok=True)
for ds in DATASETS:
    b = lgb.Booster(model_file=f"{H}/../predictions/student_{ds}.txt"); F, V, L, R, roots = [], [], [], [], []
    def walk(n):
        i = len(F)
        F.append(0); V.append(0.); L.append(-1); R.append(-1)
        if "leaf_value" in n: V[i] = n["leaf_value"]; return i
        F[i], V[i] = n["split_feature"], n["threshold"]; assert n["decision_type"] == "<="
        L[i] = walk(n["left_child"]); R[i] = walk(n["right_child"]); return i
    nt = b.best_iteration if b.best_iteration > 0 else b.num_trees()
    for t in b.dump_model()["tree_info"][:nt]: roots.append(walk(t["tree_structure"]))
    a = lambda ty, n, v, f: f"static const {ty} {n}[{len(v)}]={{{','.join(f % x for x in v)}}};\n"
    src = "#include <stdint.h>\n" + a("uint8_t", "F", F, "%d") + a("float", "V", V, "%.9ef") + a("int16_t", "L", L, "%d") + a("int16_t", "R", R, "%d") + a("uint16_t", "T", roots, "%d")
    src += f"float soh(const float*x){{float s=0;for(int t=0;t<{len(roots)};t++){{int i=T[t];while(L[i]>=0)i=x[F[i]]<=V[i]?L[i]:R[i];s+=V[i];}}return s;}}\n"
    p = f"{H}/../embedded/student_{ds}.c"; open(p, "w").write(src); assert len(F) < 32768
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", p, "-o", f"{d}/h.so"], check=True); f = ctypes.CDLL(f"{d}/h.so").soh; f.restype = ctypes.c_float; f.argtypes = [ctypes.c_void_p]
        X = np.random.default_rng(0).normal(0, 1.5, (5000, b.num_feature())).astype(np.float32); t0 = time.perf_counter(); y = np.array([f(x.ctypes.data) for x in X]); us = (time.perf_counter() - t0) / len(X) * 1e6
        err = np.abs(y - b.predict(X, num_iteration=nt)).max()
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "thumb-freestanding-eabihf", "-mcpu=cortex_m4", "-Os", "-c", p, "-o", f"{d}/m.o"], check=True)
        size = sum(s["sh_size"] for s in ELFFile(open(f"{d}/m.o", "rb")).iter_sections() if s["sh_flags"] & 2 and s["sh_type"] == "SHT_PROGBITS" and ".ARM.ex" not in s.name)
    rows.append(dict(ds=ds, trees=len(roots), nodes=len(F), cortex_m4_bytes=size, host_us=us, max_abs_diff_soh=err))
d = pd.DataFrame(rows); d.to_csv(f"{H}/../tables/embedded_size.csv", index=False); print(d.to_string())

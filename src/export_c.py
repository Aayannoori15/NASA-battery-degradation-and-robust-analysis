"""LightGBM -> C (single precision), with a host check and the Cortex-M4F flash size. Needs gcc, ziglang, pyelftools.
Thresholds are rounded down to single precision, so every branch taken on a float input equals LightGBM's."""
import ctypes, subprocess, sys, tempfile
import numpy as np


def floor32(v):
    f = np.float32(v); return float(f if float(f) <= v else np.nextafter(f, np.float32(-np.inf)))


def boundary_inputs(booster, X, n=20000, seed=0):
    """Real rows with one input moved onto, or one float step beside, a split threshold."""
    rng = np.random.default_rng(seed); q = []
    def walk(t):
        if "split_feature" in t: q.append((t["split_feature"], floor32(t["threshold"]))); walk(t["left_child"]); walk(t["right_child"])
    [walk(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]
    Z = np.asarray(X, np.float32)[rng.integers(0, len(X), n)].copy(); k = rng.integers(0, len(q), n); d = rng.integers(-1, 2, n)
    for a in range(n):
        c, v = q[k[a]]; v = np.float32(v)
        if abs(v) < 1e-30: Z[a, c] = d[a] * np.float32(1e-30)          # LightGBM writes "zero" as +/-1e-35: test 0 and tiny values
        else: Z[a, c] = v if d[a] == 0 else np.nextafter(v, np.float32(d[a] * np.inf))
    return Z


def export(booster, path, X, title, name="soh_predict"):
    """Writes the C file and returns its size and its largest difference from LightGBM on X and beside split thresholds."""
    F, V, L, R, roots = [], [], [], [], []
    def walk(n):
        i = len(F); F.append(0); V.append(0.); L.append(-1); R.append(-1)
        if "leaf_value" in n: V[i] = n["leaf_value"]; return i
        assert n["decision_type"] == "<="; F[i], V[i] = n["split_feature"], floor32(n["threshold"]); L[i] = walk(n["left_child"]); R[i] = walk(n["right_child"]); return i
    nt = booster.best_iteration if booster.best_iteration > 0 else booster.num_trees()
    for t in booster.dump_model()["tree_info"][:nt]: roots.append(walk(t["tree_structure"]))
    assert len(F) < 32768; a = lambda ty, n, v, f: f"static const {ty} {n}[{len(v)}]={{{','.join(f % x for x in v)}}};\n"
    src = f"/* {title}: {nt} trees, {booster.num_feature()} inputs in the order given in student_inputs.txt. Returns SOH (1 = rated capacity).\n   Every input must be present and finite, and the cell must have at least three usable charging windows. */\n#include <stdint.h>\n"
    src += a("uint8_t", "F", F, "%d") + a("float", "V", V, "%.9ef") + a("int16_t", "L", L, "%d") + a("int16_t", "R", R, "%d") + a("uint16_t", "T", roots, "%d")
    src += f"float {name}(const float*x){{float s=0;for(int t=0;t<{len(roots)};t++){{int i=T[t];while(L[i]>=0)i=x[F[i]]<=V[i]?L[i]:R[i];s+=V[i];}}return s;}}\n"
    open(path, "w").write(src); X = np.asarray(X, np.float32)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", path, "-o", f"{d}/h.so"], check=True); f = getattr(ctypes.CDLL(f"{d}/h.so"), name); f.restype = ctypes.c_float; f.argtypes = [ctypes.c_void_p]
        dif = lambda Z: float(np.abs(np.array([f(x.ctypes.data) for x in Z]) - booster.predict(Z.astype(float), num_iteration=nt)).max()); d1, d2 = dif(X), dif(boundary_inputs(booster, X))
        from elftools.elf.elffile import ELFFile
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "thumb-freestanding-eabihf", "-mcpu=cortex_m4", "-Os", "-c", path, "-o", f"{d}/m.o"], check=True)
        with open(f"{d}/m.o", "rb") as o: size = sum(s["sh_size"] for s in ELFFile(o).iter_sections() if s["sh_flags"] & 2 and s["sh_type"] == "SHT_PROGBITS" and ".ARM.ex" not in s.name)
    return dict(trees=nt, nodes=len(F), inputs=booster.num_feature(), cortex_m4_flash_bytes=size, input_vector_bytes=4 * booster.num_feature(), max_diff_real_windows_pp=100 * d1, max_diff_at_thresholds_pp=100 * d2)

"""LightGBM -> C (single precision), with a host check and the Cortex-M4F flash size. Needs gcc, ziglang, pyelftools."""
import ctypes, subprocess, sys, tempfile, time
import numpy as np


def export(booster, path, X, name="soh_predict"):
    F, V, L, R, roots = [], [], [], [], []
    def walk(n):
        i = len(F); F.append(0); V.append(0.); L.append(-1); R.append(-1)
        if "leaf_value" in n: V[i] = n["leaf_value"]; return i
        assert n["decision_type"] == "<="; F[i], V[i] = n["split_feature"], n["threshold"]; L[i] = walk(n["left_child"]); R[i] = walk(n["right_child"]); return i
    nt = booster.best_iteration if booster.best_iteration > 0 else booster.num_trees()
    for t in booster.dump_model()["tree_info"][:nt]: roots.append(walk(t["tree_structure"]))
    assert len(F) < 32768; a = lambda ty, n, v, f: f"static const {ty} {n}[{len(v)}]={{{','.join(f % x for x in v)}}};\n"
    src = f"/* Distilled LightGBM: {nt} trees, {booster.num_feature()} inputs in the order given in student_inputs.txt. Returns SOH (1 = rated capacity). */\n#include <stdint.h>\n"
    src += a("uint8_t", "F", F, "%d") + a("float", "V", V, "%.9ef") + a("int16_t", "L", L, "%d") + a("int16_t", "R", R, "%d") + a("uint16_t", "T", roots, "%d")
    src += f"float {name}(const float*x){{float s=0;for(int t=0;t<{len(roots)};t++){{int i=T[t];while(L[i]>=0)i=x[F[i]]<=V[i]?L[i]:R[i];s+=V[i];}}return s;}}\n"
    open(path, "w").write(src); X = np.asarray(X, np.float32)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", path, "-o", f"{d}/h.so"], check=True); f = getattr(ctypes.CDLL(f"{d}/h.so"), name); f.restype = ctypes.c_float; f.argtypes = [ctypes.c_void_p]
        t0 = time.perf_counter(); y = np.array([f(x.ctypes.data) for x in X]); us = (time.perf_counter() - t0) / len(X) * 1e6
        from elftools.elf.elffile import ELFFile
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "thumb-freestanding-eabihf", "-mcpu=cortex_m4", "-Os", "-c", path, "-o", f"{d}/m.o"], check=True)
        with open(f"{d}/m.o", "rb") as o: size = sum(s["sh_size"] for s in ELFFile(o).iter_sections() if s["sh_flags"] & 2 and s["sh_type"] == "SHT_PROGBITS" and ".ARM.ex" not in s.name)
    return dict(trees=nt, nodes=len(F), inputs=booster.num_feature(), cortex_m4_flash_bytes=size, host_us_per_call=us, max_abs_diff_soh=float(np.abs(y - booster.predict(X, num_iteration=nt)).max()))

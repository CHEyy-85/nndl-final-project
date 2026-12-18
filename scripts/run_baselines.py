"""Write every classical baseline's predictions in the results/<method>/ format.

    python scripts/run_baselines.py tune     # pick IMM's switch probability p on val.npz
    python scripts/run_baselines.py run      # all methods, all files (skips finished files)
    python scripts/run_baselines.py time     # single-process timing on 200 sequences

Methods (results/<name>/):
    kf_clair        clairvoyant Kalman filter, told the mode path (no p_b)
    bank64          exact Bayes over the 64 mode histories, Gaussian noise
    imm, rimm       IMM and robust IMM (VB update + Student-t likelihood), p from `tune`
    rbpf_N1000      Rao-Blackwellized PF, every file
    rbpf_N{100,300,3000,10000}  main test files only (error against compute)

Each file holds x_hat (float32), p_b (float32, not for kf_clair), seconds (single-core
CPU seconds summed over work units) and device, matching results/tf_L4/. Injection
files hold (7, 500, ...) arrays, one row per amplitude in a_grid.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import generator as g  # noqa: E402
from src.filters import bank64, imm, kf_clair, rbpf  # noqa: E402

MAIN = [f"main_nu{n}" for n in ("inf", "10", "5", "3")]
INJECT = [f"inject_nu{n}" for n in ("inf", "10", "5", "3")]
ALL = MAIN + INJECT + ["val"]
RBPF_SWEEP = (100, 300, 3000, 10000)
P_GRID = (0.002, 0.005, 0.01, 1 / 62, 0.03, 0.05, 0.1)
TUNING = ROOT / "reports" / "imm_tuning.json"
CHUNK = 250


def data_path(name):
    return ROOT / "data" / ("val" if name == "val" else "test") / f"{name}.npz"


def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip() or platform.processor()
    except OSError:
        return platform.processor()


def tuned_p():
    if not TUNING.exists():
        sys.exit("run `python scripts/run_baselines.py tune` first")
    t = json.loads(TUNING.read_text())
    return t["imm"]["p"], t["rimm"]["p"]


def methods():
    p_imm, p_rimm = tuned_p()
    m = {
        "kf_clair": (lambda b, y, seed: kf_clair(y, b["A"], b["c"], b["s"]), ALL),
        "bank64": (lambda b, y, seed: bank64(y, b["A"], b["c"]), ALL),
        "imm": (lambda b, y, seed: imm(y, b["A"], b["c"], b["u"], p=p_imm), ALL),
        "rimm": (lambda b, y, seed: imm(y, b["A"], b["c"], b["u"], p=p_rimm, robust=True), ALL),
        "rbpf_N1000": (lambda b, y, seed: rbpf(y, b["A"], b["c"], b["u"], N=1000, seed=seed), ALL),
    }
    for N in RBPF_SWEEP:
        m[f"rbpf_N{N}"] = (lambda b, y, seed, N=N: rbpf(y, b["A"], b["c"], b["u"], N=N, seed=seed,
                                                     chunk=max(1, 100_000 // N)), MAIN)
    return m


def _unit(args):
    """One work unit: a method on sequences [lo, hi) of one file (and one amplitude)."""
    method, fname, amp_i, lo, hi = args
    fn = methods()[method][0]
    b = {k: v[lo:hi] if np.ndim(v) and len(v) == hi_len(fname) else v
         for k, v in g.load(data_path(fname)).items()}
    y = b["y"] if amp_i is None else g.inject(b["y"], b["a_grid"][amp_i], int(b["t_o"]))
    seed = np.random.SeedSequence([ALL.index(fname), 99 if amp_i is None else amp_i, lo]).generate_state(1)[0]
    t0 = time.process_time()
    out = fn(b, y, int(seed))
    return method, fname, amp_i, lo, hi, out["x_hat"], out.get("p_b"), time.process_time() - t0


_LEN = {}


def hi_len(fname):
    if fname not in _LEN:
        with np.load(data_path(fname)) as f:
            _LEN[fname] = len(f["y"])
    return _LEN[fname]


def run(args):
    meth = methods()
    todo, units = [], []
    for name, (_, files) in meth.items():
        if args.methods and name not in args.methods:
            continue
        for fname in files:
            dest = ROOT / "results" / name / f"{fname}.npz"
            if dest.exists() and not args.force:
                continue
            todo.append((name, fname))
            J = hi_len(fname)
            amps = [None] if fname.startswith(("main", "val")) else range(7)
            units += [(name, fname, a, lo, min(lo + CHUNK, J)) for a in amps for lo in range(0, J, CHUNK)]
    # slow units first so the pool stays busy at the end
    cost = lambda u: int(u[0].split("_N")[1]) if u[0].startswith("rbpf") else 1
    units.sort(key=cost, reverse=True)
    print(f"{len(todo)} files, {len(units)} work units, {args.workers} workers", flush=True)

    acc = {}
    remaining = {k: 0 for k in todo}
    for u in units:
        remaining[(u[0], u[1])] += 1
    t0 = time.time()
    with Pool(args.workers) as pool:
        for method, fname, amp_i, lo, hi, x_hat, p_b, sec in pool.imap_unordered(_unit, units):
            key = (method, fname)
            if key not in acc:
                J = hi_len(fname)
                shape = (J,) if amp_i is None else (7, J)
                acc[key] = {"x_hat": np.zeros(shape + (g.T, 2), np.float32),
                            "p_b": None if p_b is None else np.zeros(shape + (g.T,), np.float32),
                            "seconds": 0.0}
            idx = (slice(lo, hi),) if amp_i is None else (amp_i, slice(lo, hi))
            acc[key]["x_hat"][idx] = x_hat
            if p_b is not None:
                acc[key]["p_b"][idx] = p_b
            acc[key]["seconds"] += sec
            remaining[key] -= 1
            if remaining[key] == 0:
                a = acc.pop(key)
                dest = ROOT / "results" / method / f"{fname}.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                extra = {} if a["p_b"] is None else {"p_b": a["p_b"]}
                np.savez_compressed(dest, x_hat=a["x_hat"], **extra, seconds=np.float64(a["seconds"]),
                                    device=np.str_(f"cpu ({cpu_name()}), single-core seconds summed"))
                print(f"[{time.time() - t0:7.0f}s] {method:>12} {fname:<12} {a['seconds']:8.1f} cpu-s",
                      flush=True)


def tune(args):
    """Choose p for IMM and robust IMM by state MSE on val.npz (the training mixture)."""
    b = g.load(data_path("val"))
    x = b["x"][:, 1:]
    out = {}
    for name, robust in (("imm", False), ("rimm", True)):
        scores = {}
        for p in P_GRID:
            xh = imm(b["y"], b["A"], b["c"], b["u"], p=p, robust=robust)["x_hat"]
            scores[p] = float(((xh - x) ** 2).sum(-1).mean())
            print(f"{name:>5} p={p:.4f}  val MSE {scores[p]:.5f}", flush=True)
        best = min(scores, key=scores.get)
        out[name] = {"p": best, "val_mse": scores[best],
                     "grid": [{"p": p, "val_mse": v} for p, v in scores.items()]}
        print(f"{name}: p = {best:.4f}", flush=True)
    TUNING.write_text(json.dumps(out, indent=2) + "\n")


def timing(args):
    """Single process, one thread: ms per sequence on the first 200 sequences of main_nu3."""
    b = {k: v[:200] if np.ndim(v) and len(v) == 2000 else v for k, v in g.load(data_path("main_nu3")).items()}
    rows = []
    for name, (fn, _) in methods().items():
        reps = 1 if name.startswith("rbpf") else 5
        best = np.inf
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(b, b["y"], 0)
            best = min(best, time.perf_counter() - t0)
        rows.append((name, 1000 * best / len(b["y"])))
        print(f"{name:>12}: {rows[-1][1]:9.3f} ms/sequence", flush=True)
    dest = ROOT / "reports" / "baseline_timing.csv"
    dest.write_text("method,ms_per_sequence,device,threads,sequences\n" + "".join(
        f"{n},{ms:.4f},{cpu_name()},1,{len(b['y'])}\n" for n, ms in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["tune", "run", "time"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--methods", nargs="*", help="subset of method names")
    ap.add_argument("--force", action="store_true", help="recompute files that exist")
    a = ap.parse_args()
    {"tune": tune, "run": run, "time": timing}[a.command](a)

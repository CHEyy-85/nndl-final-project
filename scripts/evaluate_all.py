"""Score every method in results/ on the main and injection test files.

    python scripts/evaluate_all.py            # writes reports/results_all.json

Methods are folders of results/ holding the README Section 5 format (x_hat, optional p_b).
The reference is results/bayes_reference (exact history bank at nu = inf, convergence-checked
quadrature of the exact Bayes recursion at nu < inf). Gaps are paired over sequences.

Metrics (outline Section "Evaluation", without the bound):
  accuracy   mean state MSE +- SE, median with bootstrap 95% CI, paired gap to the reference,
             no-switch / switch / post-switch (10 steps from tau) MSE, mode accuracy,
             switch detection delay (steps until P(new mode) > 0.5).
  switch     E_sw(k), k = -5..15, recovery time R (first k after which E_sw stays within
             10% of the clairvoyant KF), excess cumulative error D_sw = sum_{k=0}^{15}
             (E_sw - E_sw_clair), split by tertile of ||A_a - A_b||_F.
  influence  per amplitude a: influence along P c in noise SDs (= a for a Kalman filter),
             mean ||shift|| at t_o, excess MSE over t = 30..40 against a = 0,
             mean max |shift in P(mode b)| over t = 30..40, mode accuracy there.
  compute    ms per sequence from reports/baseline_timing.csv, reports/width_timing.csv and
             the reference files' recorded compute seconds.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import generator as g  # noqa: E402
from src.kalman import kf_predict, kf_update  # noqa: E402

REF = "bayes_reference"
METHODS = ["bayes_reference", "rbpf_N1000", "tf_L4", "tf_L4_d64", "tf_L4_d32",
           "rimm", "imm", "bank64", "kf_clair",
           "rbpf_N100", "rbpf_N300", "rbpf_N3000", "rbpf_N10000"]
NUS = ["inf", "10", "5", "3"]
K = np.arange(-5, 16)
WIN = slice(29, 40)            # t = 30..40, 0-based indices into x_hat
BOOT = 2000


def load(method, fname):
    path = ROOT / "results" / method / f"{fname}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("x_hat", "p_b", "seconds") if k in z.files}


def boot_median_ci(per, rng):
    idx = rng.integers(0, len(per), (BOOT, len(per)))
    meds = np.median(per[idx], axis=1)
    return [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]


def switch_curves(err, tau, idx):
    """E_sw(k) over the sequences idx that switch: err (J, T) per-step squared error."""
    rows = np.arange(len(idx))[:, None]
    cols = tau[idx][:, None] - 1 + K[None, :]
    return err[idx][rows, cols].mean(0)


def recovery(e, e_clair):
    ok = e <= 1.1 * e_clair
    k0 = int(np.nonzero(K == 0)[0][0])
    for i in range(k0, len(K)):
        if ok[i:].all():
            return int(K[i])
    return None                              # not within 10% by k = 15


def detection_delays(p_b, s, tau, idx):
    out = []
    for j in idx:
        k0 = tau[j] - 1
        p_new = p_b[j, k0:] if s[j, k0] == 1 else 1 - p_b[j, k0:]
        hit = np.nonzero(p_new > 0.5)[0]
        out.append(hit[0] if len(hit) else np.inf)
    return np.array(out, float)


def main_file(nu, rng):
    d = g.load(ROOT / "data" / "test" / f"main_nu{nu}.npz")
    x, s, tau = d["x"][:, 1:], d["s"], d["tau"]
    sw = np.nonzero(tau > 0)[0]
    dA = np.linalg.norm(d["A"][:, 0] - d["A"][:, 1], axis=(1, 2))
    edges = np.quantile(dA[sw], [1 / 3, 2 / 3])
    tert = np.digitize(dA[sw], edges)                     # 0 = most similar regimes
    post = np.zeros(x.shape[:2], bool)
    for j in sw:
        post[j, tau[j] - 1:tau[j] + 9] = True
    errs = {}
    for m in METHODS:
        o = load(m, f"main_nu{nu}")
        if o is not None:
            errs[m] = (o, ((o["x_hat"] - x) ** 2).sum(-1))
    ref = errs[REF][1].mean(1)
    clair = errs["kf_clair"][1]
    curves_clair = switch_curves(clair, tau, sw)
    out = {}
    for m, (o, e) in errs.items():
        per = e.mean(1)
        dd = per - ref
        r = {"mse": float(per.mean()), "mse_se": float(per.std(ddof=1) / np.sqrt(len(per))),
             "median": float(np.median(per)), "median_ci": boot_median_ci(per, rng),
             "gap": float(dd.mean()), "gap_se": float(dd.std(ddof=1) / np.sqrt(len(dd))),
             "gap_pct": float(100 * dd.mean() / ref.mean()),
             "gap_pct_se": float(100 * dd.std(ddof=1) / np.sqrt(len(dd)) / ref.mean()),
             "mse_noswitch": float(per[tau < 0].mean()), "mse_switch": float(per[sw].mean()),
             "mse_post": float(e[post].mean())}
        Esw = switch_curves(e, tau, sw)
        r["switch"] = {"k": K.tolist(), "E": Esw.tolist(), "peak": float(Esw[K >= 0].max()),
                       "R": recovery(Esw, curves_clair),
                       "D": float((Esw - curves_clair)[K >= 0].sum()), "by_tertile": []}
        for t in range(3):
            idx = sw[tert == t]
            Et, Ec = switch_curves(e, tau, idx), switch_curves(clair, tau, idx)
            r["switch"]["by_tertile"].append({"n": int(len(idx)), "E": Et.tolist(), "R": recovery(Et, Ec),
                                              "D": float((Et - Ec)[K >= 0].sum())})
        if "p_b" in o:
            pb = o["p_b"]
            r["mode_acc"] = float(((pb > 0.5) == (s == 1)).mean())
            dl = detection_delays(pb, s, tau, sw)
            r["delay_median"] = float(np.median(dl))
            r["detect_10"] = float((dl < 10).mean())
            r["never"] = float(np.isinf(dl).mean())
            for t in range(3):
                dt = dl[tert == t]
                r["switch"]["by_tertile"][t]["delay_median"] = float(np.median(dt))
            # P(new mode) aligned at the switch
            rows = np.arange(len(sw))[:, None]
            cols = tau[sw][:, None] - 1 + K[None, :]
            new_is_b = (s[sw, tau[sw] - 1] == 1)[:, None]
            p_new = np.where(new_is_b, pb[sw][rows, cols], 1 - pb[sw][rows, cols])
            r["switch"]["p_new"] = p_new.mean(0).tolist()
        if "seconds" in o:
            r["seconds"] = float(o["seconds"])
        out[m] = r
    out["_info"] = {"n": int(len(x)), "n_switch": int(len(sw)), "tertile_edges": edges.tolist()}
    return out


def clair_direction(d):
    """Unit-free direction P c at t_o from the clairvoyant KF's predicted covariance (y-independent)."""
    J, t_o = len(d["y"]), int(d["t_o"])
    A_path = g.a_path(d)
    m, P = np.zeros((J, 2)), np.broadcast_to(np.eye(2), (J, 2, 2)).copy()
    for k in range(t_o):
        m, P = kf_predict(m, P, A_path[:, k], d["q"])
        if k == t_o - 1:
            break
        m, P, _ = kf_update(m, P, d["y"][:, k], d["c"], d["r"])
    Pc = np.einsum("jab,jb->ja", P, d["c"])
    S0 = np.einsum("ja,ja->j", d["c"], Pc)
    return Pc, S0


def inject_file(nu):
    d = g.load(ROOT / "data" / "test" / f"inject_nu{nu}.npz")
    x, s, t_o, a_grid, r = d["x"][:, 1:], d["s"], int(d["t_o"]), d["a_grid"], float(d["r"])
    Pc, S0 = clair_direction(d)
    out = {"a": a_grid.tolist()}
    for m in METHODS:
        o = load(m, f"inject_nu{nu}")
        if o is None:
            continue
        xh = o["x_hat"].astype(float)
        e_win = ((xh[:, :, WIN] - x[None, :, WIN]) ** 2).sum(-1).mean((1, 2))   # (7,)
        shift = xh[:, :, t_o - 1] - xh[0][None, :, t_o - 1]                       # (7, J, 2)
        coef = np.einsum("ija,ja->ij", shift, Pc) / np.einsum("ja,ja->j", Pc, Pc)
        infl = (coef * (S0 + r) / np.sqrt(r)).mean(1)          # a Kalman filter with R = r gives a
        rr = {"mse_win": e_win.tolist(), "excess_win": (e_win - e_win[0]).tolist(),
              "influence": infl.tolist(),
              "shift_norm": np.linalg.norm(shift, axis=-1).mean(1).tolist()}
        if "p_b" in o:
            pb = o["p_b"].astype(float)
            dpb = np.abs(pb[:, :, WIN] - pb[0][None, :, WIN]).max(-1).mean(1)
            # P(wrong mode) around t_o for the response figure (no-switch sequences)
            p_wrong = np.where(s[None, :, :] == 1, 1 - pb, pb)
            rr["dpb_max"] = dpb.tolist()
            rr["mode_acc_win"] = ((pb[:, :, WIN] > 0.5) == (s[None, :, WIN] == 1)).mean((1, 2)).tolist()
            rr["p_wrong"] = p_wrong[:, :, t_o - 1 + K].mean(1).tolist()
        out[m] = rr
    return out


def compute_costs():
    """ms per sequence for each method, with the hardware it was measured on."""
    c = {}
    path = ROOT / "reports" / "baseline_timing.csv"
    if path.exists():
        for row in csv.DictReader(path.open()):
            c[row["method"]] = {"ms": float(row["ms_per_sequence"]), "device": row["device"] + ", 1 thread"}
    for row in csv.DictReader((ROOT / "reports" / "width_timing.csv").open()):
        name = {"128": "tf_L4", "64": "tf_L4_d64", "32": "tf_L4_d32"}[row["width"]]
        key = "gpu_batch" if row["batch"] != "1" else "gpu_single"
        c.setdefault(name, {})[key] = {"ms": float(row["median_ms_per_sequence"]),
                                       "device": f"{row['device']}, batch {row['batch']}"}
    for name in ("tf_L4", "tf_L4_d64", "tf_L4_d32"):
        secs = [load(name, f"main_nu{nu}")["seconds"] for nu in NUS]
        c[name]["cpu_batch"] = {"ms": float(1000 * np.sum(secs) / 8000), "device": "CPU, batch 256 (export run)"}
    per = {}
    for nu in ["10", "5", "3"]:
        with np.load(ROOT / "results" / REF / f"main_nu{nu}.npz") as z:
            per[nu] = 1000 * float(z["sequence_compute_seconds"]) / len(z["x_hat"])
            dev = str(z["device"])
    c[REF] = {"ms_by_nu": per, "ms": float(np.mean(list(per.values()))),
              "device": dev + " (CPU-seconds, includes the convergence-check grids)"}
    return c


def main():
    rng = np.random.default_rng(0)
    res = {"main": {}, "inject": {}}
    for nu in NUS:
        print(f"main_nu{nu}", flush=True)
        res["main"][nu] = main_file(nu, rng)
        print(f"inject_nu{nu}", flush=True)
        res["inject"][nu] = inject_file(nu)
    # main-test average over the four files (8,000 sequences), paired gap pooled
    res["main"]["avg"] = {}
    for m in METHODS:
        if all(m in res["main"][nu] for nu in NUS):
            rows = [res["main"][nu][m] for nu in NUS]
            res["main"]["avg"][m] = {
                "mse": float(np.mean([r["mse"] for r in rows])),
                "gap_pct": float(100 * np.mean([r["gap"] for r in rows])
                                 / np.mean([res["main"][nu][REF]["mse"] for nu in NUS]))}
            if "mode_acc" in rows[0]:
                res["main"]["avg"][m]["mode_acc"] = float(np.mean([r["mode_acc"] for r in rows]))
    res["compute"] = compute_costs()
    dest = ROOT / "reports" / "results_all.json"
    dest.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

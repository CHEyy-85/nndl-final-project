"""Plot example test sequences: noisy measurements, the noise-free signal, and the state.

Run from the repo root:   python scripts/plot_examples.py
Writes figures/example_sequences.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generator import load  # noqa: E402

BLUE, ORANGE, AQUA, GRAY, TEXT2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#666666"
MODE_COLOR = {0: BLUE, 1: ORANGE}
MODE_NAME = {0: "a", 1: "b"}


def describe_A(A):
    rho = np.sqrt(abs(np.linalg.det(A)))
    phi = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    return f"rotates {phi:.0f}°/step, damping {rho:.2f}"


def pick(d, want_switch, rng):
    """A sequence with (or without) a switch, preferring one with a visible outlier."""
    r = float(d["r"])
    v = d["y"] - np.einsum("ji,jti->jt", d["c"], d["x"][:, 1:])
    ok = (d["tau"] > 0) if want_switch else (d["tau"] == -1)
    big = np.abs(v).max(1) > 4 * np.sqrt(r)
    cand = np.flatnonzero(ok & big) if np.isfinite(d["nu"][0]) else np.flatnonzero(ok)
    if want_switch:   # also want clearly different regimes
        diff = np.linalg.norm(d["A"][:, 0] - d["A"][:, 1], axis=(1, 2))
        cand = cand[diff[cand] > np.median(diff)]
    return int(rng.choice(cand))


def main():
    rng = np.random.default_rng(0)
    rows = [("main_nuinf", False), ("main_nuinf", True), ("main_nu10", True),
            ("main_nu3", False), ("main_nu3", True)]
    fig, axes = plt.subplots(len(rows), 3, figsize=(16, 3.1 * len(rows)),
                             gridspec_kw={"width_ratios": [2.2, 2.2, 1]})
    for row, (name, sw) in zip(axes, rows):
        d = load(ROOT / "data" / "test" / f"{name}.npz")
        j = pick(d, sw, rng)
        y, x, s, tau, c = d["y"][j], d["x"][j], d["s"][j], int(d["tau"][j]), d["c"][j]
        r, nu, T = float(d["r"]), d["nu"][j], int(d["T"])
        t = np.arange(1, T + 1)
        clean = x[1:] @ c
        v = y - clean
        outl = np.abs(v) > 3 * np.sqrt(r)
        nu_s = "∞ (Gaussian)" if np.isinf(nu) else f"{nu:g}"
        sw_s = (f"switch {MODE_NAME[s[0]]}→{MODE_NAME[1 - s[0]]} at τ = {tau}" if tau > 0
                else f"no switch, stays in {MODE_NAME[s[0]]}")

        # shade the second regime on the time-series panels
        for ax in row[:2]:
            if tau > 0:
                ax.axvspan(tau - 0.5, T + 0.5, color=MODE_COLOR[s[-1]], alpha=0.07, lw=0)
                ax.axvline(tau - 0.5, color=TEXT2, lw=1, ls="--")
            ax.set_xlim(0.5, T + 0.5)
            ax.grid(alpha=0.25, lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        # 1) measurements
        ax = row[0]
        ax.plot(t, clean, color=BLUE, lw=2, label=r"noise-free $c^\top x_t$")
        ax.plot(t[~outl], y[~outl], "o", ms=4, color=GRAY, label=r"measurement $y_t$")
        if outl.any():
            ax.plot(t[outl], y[outl], "o", ms=7, mfc="white", mec=ORANGE, mew=2,
                    label=r"$|v_t| > 3\sqrt{r}$")
            ax.vlines(t[outl], clean[outl], y[outl], color=ORANGE, lw=1, alpha=0.6)
        ax.set_title(f"{name}.npz  #{j}:  ν = {nu_s},  {sw_s}", loc="left", fontsize=10)
        ax.set_ylabel("observation")
        ax.legend(fontsize=8, loc="upper left", frameon=False, ncol=3)

        # 2) state components
        ax = row[1]
        ax.plot(np.arange(0, T + 1), x[:, 0], color=BLUE, lw=2, label=r"$x_{t,1}$")
        ax.plot(np.arange(0, T + 1), x[:, 1], color=AQUA, lw=2, label=r"$x_{t,2}$")
        ax.set_xlim(-0.5, T + 0.5)
        ax.set_ylabel("state")
        ax.set_title(f"$A_a$: {describe_A(d['A'][j, 0])}\n$A_b$: {describe_A(d['A'][j, 1])}",
                     loc="left", fontsize=9)
        ax.legend(fontsize=8, loc="upper left", frameon=False, ncol=2)

        # 3) phase portrait, coloured by the mode that produced each step
        ax = row[2]
        for k in range(T):
            ax.plot(x[k:k + 2, 0], x[k:k + 2, 1], color=MODE_COLOR[s[k]], lw=1.6)
        ax.plot(*x[0], "o", ms=7, mfc="white", mec="black", mew=1.5)
        ax.plot(*x[-1], "o", ms=7, color="black")
        lim = np.abs(x).max() * 1.15
        ax.annotate("", xy=c * lim * 0.6, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1.2))
        ax.text(*(c * lim * 0.68), "c", color=TEXT2, fontsize=9, ha="center", va="center")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
        ax.set_title("phase: mode a / mode b", fontsize=9, loc="left")
        ax.grid(alpha=0.25, lw=0.6)

    for ax in axes[:, :2].ravel():          # headroom so the legends sit above the data
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.3 * (hi - lo))
    for ax in axes[-1, :2]:
        ax.set_xlabel("time t")
    fig.suptitle("Example test sequences (shaded = after the switch; phase panel: ○ start x₀, ● end; "
                 "blue = mode a, orange = mode b)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = ROOT / "figures" / "example_sequences.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()

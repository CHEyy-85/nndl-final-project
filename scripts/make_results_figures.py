"""Figures and LaTeX tables for the results section, from reports/results_all.json.

    python scripts/evaluate_all.py && python scripts/make_results_figures.py

Writes figures/results_{gap,influence,switch,cost}.pdf (+ .png) and report/results_tables.tex.
Colors follow the dataviz default categorical order (blue, orange, aqua, yellow, magenta);
the transformer widths share the blue hue in three lightness steps, and every method also
has its own marker and line style, so identity never rests on color alone.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = json.loads((ROOT / "reports" / "results_all.json").read_text())
NUS = ["inf", "10", "5", "3"]
NU_LABEL = {"inf": r"$\infty$", "10": "10", "5": "5", "3": "3"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

STYLE = {  # name, color, marker, linestyle
    "bayes_reference": ("Quadrature (reference)", INK, "s", "-"),
    "rbpf_N1000": ("RBPF, $N{=}1000$", "#f47230", "o", "-"),
    "tf_L4": ("Transformer $d{=}128$", "#0f4a96", "D", "-"),
    "tf_L4_d64": ("Transformer $d{=}64$", "#257de0", "D", "--"),
    "tf_L4_d32": ("Transformer $d{=}32$", "#84b9f3", "D", ":"),
    "rimm": ("Robust IMM", "#00b894", "^", "-"),
    "imm": ("IMM", "#f2a600", "v", "-"),
    "bank64": ("64-history bank", "#ee7fac", "P", "-"),
    "kf_clair": ("Clairvoyant KF", INK2, "x", ":"),
}
TF = ["tf_L4", "tf_L4_d64", "tf_L4_d32"]

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.frameon": False,
    "pdf.fonttype": 42, "font.family": "serif",
})
FIG = ROOT / "figures"
W = 5.5  # NeurIPS text width, inches


def style(m, **kw):
    name, col, mk, ls = STYLE[m]
    return dict(label=name, color=col, marker=mk, linestyle=ls, **kw)


def legend(fig, axes, ncol=5, y=1.13):
    """One legend for the figure, in the fixed STYLE order, without duplicates."""
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    order = [v[0] for v in STYLE.values()]
    labels = sorted(seen, key=lambda l: order.index(l) if l in order else len(order))
    fig.legend([seen[l] for l in labels], labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F1: gap vs nu
def fig_gap():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2))
    xs = np.arange(4)
    for ax, methods, title in (
            (axes[0], ["kf_clair", "bank64", "imm", "rimm", "tf_L4", "rbpf_N1000", "bayes_reference"],
             "(a) all methods"),
            (axes[1], ["tf_L4_d32", "tf_L4_d64", "tf_L4", "rimm", "rbpf_N1000", "bayes_reference"],
             "(b) near the reference")):
        for m in methods:
            g = [RES["main"][nu][m]["gap_pct"] for nu in NUS]
            se = [RES["main"][nu][m]["gap_pct_se"] for nu in NUS]
            ax.errorbar(xs, g, yerr=se, capsize=1.5, elinewidth=0.6, **style(m))
        ax.set_xticks(xs, [NU_LABEL[n] for n in NUS])
        ax.set_xlabel(r"degrees of freedom $\nu$ (heavier tails $\rightarrow$)")
        ax.set_title(title, loc="left", color=INK)
    axes[0].set_ylabel("MSE gap to reference (%)")
    axes[1].set_ylim(-0.4, 4.6)
    legend(fig, axes)
    fig.tight_layout()
    save(fig, "results_gap")


# ---------------------------------------------------------------- F2: influence
def fig_influence():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    for ax, nu in zip(axes, ["inf", "3"]):
        inj = RES["inject"][nu]
        a = np.array(inj["a"])
        for m in ["kf_clair", "bank64", "imm", "rimm", "bayes_reference", "rbpf_N1000"] + TF:
            ax.plot(a, inj[m]["influence"], **style(m))
        ax.set_xlabel(r"outlier size $a$ (noise s.d.)")
        ax.set_title(rf"({'a' if nu == 'inf' else 'b'}) $\nu = {NU_LABEL[nu].strip('$')}$", loc="left", color=INK)
    axes[0].set_ylabel(r"influence at $t_o$ (noise s.d.)")
    legend(fig, axes)
    fig.tight_layout()
    save(fig, "results_influence")


# ---------------------------------------------------------------- F3: switch response
def fig_switch(nu="3"):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2))
    main = RES["main"][nu]
    k = np.array(main["bayes_reference"]["switch"]["k"])
    for m in ["kf_clair", "imm", "rimm", "tf_L4_d32", "tf_L4", "rbpf_N1000", "bayes_reference"]:
        axes[0].plot(k, main[m]["switch"]["E"], **style(m))
    axes[0].axvline(0, color=AXIS, lw=0.8)
    axes[0].set_xlabel(r"steps since the switch, $k = t - \tau$")
    axes[0].set_ylabel(r"$E^{\mathrm{sw}}(k)$, state MSE")
    axes[0].set_title(rf"(a) error around a switch, $\nu={nu}$", loc="left", color=INK)
    inj = RES["inject"][nu]
    i20 = inj["a"].index(20.0)
    for m in ["rimm", "tf_L4", "rbpf_N1000", "bayes_reference"]:
        st = style(m)
        axes[1].plot(k, main[m]["switch"]["p_new"], **st)
        st.pop("label")
        st["linestyle"] = (0, (1, 1.2))
        st["marker"] = None
        axes[1].plot(k, inj[m]["p_wrong"][i20], **st)
    axes[1].axvline(0, color=AXIS, lw=0.8)
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_xlabel(r"steps since the switch or outlier")
    axes[1].set_ylabel("probability of the other mode")
    axes[1].set_title(r"(b) real switch (solid) vs. $a{=}20$ outlier (dotted)", loc="left", color=INK)
    legend(fig, axes, ncol=4)
    fig.tight_layout()
    save(fig, "results_switch")


# ---------------------------------------------------------------- F4: error vs compute
def fig_cost(nu="3"):
    c, main = RES["compute"], RES["main"][nu]
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.3))
    Ns = [N for N in (100, 300, 1000, 3000, 10000) if f"rbpf_N{N}" in main and f"rbpf_N{N}" in c]
    st = style("rbpf_N1000")
    st["label"] = "RBPF, $N = 100 \\ldots 10^4$"
    ax.plot([c[f"rbpf_N{N}"]["ms"] for N in Ns], [main[f"rbpf_N{N}"]["gap_pct"] for N in Ns], **st)
    for N in Ns:
        ax.annotate(f"{N}", (c[f"rbpf_N{N}"]["ms"], main[f"rbpf_N{N}"]["gap_pct"]), fontsize=5.5,
                    color=INK2, xytext=(2, 3), textcoords="offset points")
    for m in ["imm", "rimm", "bank64"]:
        ax.plot(c[m]["ms"], main[m]["gap_pct"], linestyle="none", **{k: v for k, v in style(m).items()
                                                                     if k != "linestyle"})
    ax.plot(c["bayes_reference"]["ms"], 0.0, linestyle="none",
            **{k: v for k, v in style("bayes_reference").items() if k != "linestyle"})
    for m in TF:
        s = {k: v for k, v in style(m).items() if k != "linestyle"}
        ax.plot(c[m]["gpu_batch"]["ms"], main[m]["gap_pct"], linestyle="none", **s)
        s.pop("label")
        ax.plot(c[m]["gpu_single"]["ms"], main[m]["gap_pct"], linestyle="none", mfc="white", **s)
    ax.set_xscale("log")
    ax.set_xlabel("ms per sequence (log scale)")
    ax.set_ylabel(rf"MSE gap to reference at $\nu={nu}$ (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.text(1.03, 0.02, "transformers: filled = GPU, batch 256;\nhollow = GPU, one sequence.\n"
            "Others: one CPU thread\n(quadrature: CPU-s incl. checks).", transform=ax.transAxes,
            fontsize=5.5, color=INK2, va="bottom")
    save(fig, "results_cost")


# ---------------------------------------------------------------- LaTeX tables
ROWS = ["bayes_reference", "rbpf_N1000", "tf_L4", "tf_L4_d64", "tf_L4_d32", "rimm", "imm", "bank64", "kf_clair"]
TEX_NAME = {
    "bayes_reference": "Quadrature (reference)$^\\dagger$", "rbpf_N1000": "RBPF, $N=1000$",
    "tf_L4": "Transformer, $d=128$", "tf_L4_d64": "Transformer, $d=64$", "tf_L4_d32": "Transformer, $d=32$",
    "rimm": "Robust IMM", "imm": "IMM", "bank64": "64-history bank", "kf_clair": "Clairvoyant KF$^\\ddagger$",
}


def sg(v, nd=2):
    """Signed number for LaTeX: math minus, and no sign on a value that rounds to zero."""
    t = f"{v:+.{nd}f}"
    if float(t) == 0:
        return f"{0:.{nd}f}"
    return t.replace("-", "$-$")


def ms_text(m):
    c = RES["compute"][m]
    ms = c["gpu_batch"]["ms"] if m in TF else c["ms"]
    return f"{ms:.3f}" if ms < 1 else (f"{ms:.1f}" if ms < 100 else f"{ms:,.0f}".replace(",", "{,}"))


def table_main():
    L = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{MSE gap to reference (\%), paired} & & Mode & Time \\",
         r"\cmidrule(lr){2-5}",
         r"Method & $\nu=\infty$ & $\nu=10$ & $\nu=5$ & $\nu=3$ & Avg.\ MSE & acc.\ (\%) & (ms/seq) \\",
         r"\midrule"]
    for m in ROWS:
        if m == "bayes_reference":
            cells = [f"{RES['main'][nu][m]['mse']:.4f}" for nu in NUS]
        else:
            cells = [sg(RES['main'][nu][m]['gap_pct']) for nu in NUS]
        av = RES["main"]["avg"][m]
        acc = f"{100 * av['mode_acc']:.1f}" if "mode_acc" in av else "---"
        L.append(f"{TEX_NAME[m]} & " + " & ".join(cells) + f" & {av['mse']:.4f} & {acc} & {ms_text(m)} \\\\")
        if m in ("rbpf_N1000", "tf_L4_d32"):
            L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_full():
    L = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
         r"Method & $\nu=\infty$ & $\nu=10$ & $\nu=5$ & $\nu=3$ \\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Mean state MSE $\pm$ s.e.\ over 2{,}000 sequences}} \\"]
    for m in ROWS:
        L.append(TEX_NAME[m] + " & " + " & ".join(
            f"{RES['main'][nu][m]['mse']:.4f} $\\pm$ {RES['main'][nu][m]['mse_se']:.4f}" for nu in NUS) + r" \\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Paired gap to the reference, \% $\pm$ s.e.}} \\"]
    for m in ROWS[1:]:
        L.append(TEX_NAME[m] + " & " + " & ".join(
            f"{sg(RES['main'][nu][m]['gap_pct'])} $\\pm$ {RES['main'][nu][m]['gap_pct_se']:.2f}" for nu in NUS)
            + r" \\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Median per-sequence MSE [bootstrap 95\% CI]}} \\"]
    for m in ROWS:
        L.append(TEX_NAME[m] + " & " + " & ".join(
            f"{RES['main'][nu][m]['median']:.3f} [{RES['main'][nu][m]['median_ci'][0]:.3f}, "
            f"{RES['main'][nu][m]['median_ci'][1]:.3f}]" for nu in NUS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def r_text(R):
    return "$>15$" if R is None else str(R)


def table_switch():
    L = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{$\nu=\infty$} & & \multicolumn{4}{c}{$\nu=3$} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){7-10}",
         r"Method & Post & $\Delta^{\mathrm{sw}}$ & $R$ & Delay & & Post & $\Delta^{\mathrm{sw}}$ & $R$ & Delay \\",
         r"\midrule"]
    for m in ROWS:
        cells = []
        for nu in ("inf", "3"):
            r = RES["main"][nu][m]
            delay = f"{r['delay_median']:.0f} ({100 * r['detect_10']:.0f}\\%)" if "delay_median" in r else "---"
            cells.append(f"{r['mse_post']:.4f} & {r['switch']['D']:.3f} & {r_text(r['switch']['R'])} & {delay}")
        L.append(f"{TEX_NAME[m]} & " + " & & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_tertile(nu="3"):
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{$\Delta^{\mathrm{sw}}$} & \multicolumn{3}{c}{Median delay (steps)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Method & similar & middle & different & similar & middle & different \\", r"\midrule"]
    for m in ROWS:
        if m == "kf_clair":
            continue
        bt = RES["main"][nu][m]["switch"]["by_tertile"]
        dl = " & ".join(f"{b['delay_median']:.0f}" if "delay_median" in b else "---" for b in bt)
        L.append(f"{TEX_NAME[m]} & " + " & ".join(f"{b['D']:.3f}" for b in bt) + f" & {dl} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_inject():
    amps = [0.0, 3.0, 5.0, 10.0, 20.0]
    L = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{$\nu=\infty$: MSE over $t=30..40$} & \multicolumn{5}{c}{$\nu=3$: MSE over $t=30..40$} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         r"Method & " + " & ".join(f"$a={a:g}$" for a in amps) + " & " + " & ".join(f"$a={a:g}$" for a in amps) + r" \\",
         r"\midrule"]
    for m in ROWS:
        cells = []
        for nu in ("inf", "3"):
            inj = RES["inject"][nu]
            cells += [f"{inj[m]['mse_win'][inj['a'].index(a)]:.3f}" for a in amps]
        L.append(f"{TEX_NAME[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", r"\multicolumn{11}{@{}l}{\emph{Mean largest change in $P(\text{mode } b)$ over $t=30..40$, "
          r"against $a=0$}} \\"]
    for m in ROWS:
        if "dpb_max" not in RES["inject"]["inf"][m]:
            continue
        cells = []
        for nu in ("inf", "3"):
            inj = RES["inject"][nu]
            cells += [f"{inj[m]['dpb_max'][inj['a'].index(a)]:.3f}" for a in amps]
        L.append(f"{TEX_NAME[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_cost():
    c = RES["compute"]
    L = [r"\begin{tabular}{@{}lrrl@{}}", r"\toprule",
         r"Method & ms/seq & Gap at $\nu=3$ (\%) & Hardware \\", r"\midrule"]
    for m in ["bayes_reference"] + [f"rbpf_N{N}" for N in (100, 300, 1000, 3000, 10000)] + \
             ["rimm", "imm", "bank64", "kf_clair"]:
        if m not in c:
            continue
        name = TEX_NAME[m] if m in TEX_NAME else f"RBPF, $N={m.split('_N')[1]}$"
        hw = "CPU, 8 processes; CPU-s incl.\\ checks" if m == "bayes_reference" else "Apple M3 Pro, 1 thread"
        L.append(f"{name} & {c[m]['ms']:.3g} & {sg(RES['main']['3'][m]['gap_pct'])} & {hw} \\\\")
    for m in TF:
        for key, hw in (("gpu_batch", "RTX 5070 Ti, batch 256"), ("gpu_single", "RTX 5070 Ti, batch 1"),
                        ("cpu_batch", "CPU, batch 256")):
            L.append(f"{TEX_NAME[m]} & {c[m][key]['ms']:.3g} & {sg(RES['main']['3'][m]['gap_pct'])} & {hw} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


if __name__ == "__main__":
    fig_gap()
    fig_influence()
    fig_switch()
    fig_cost()
    out = ROOT / "report" / "results_tables.tex"
    out.parent.mkdir(exist_ok=True)
    parts = {"main": table_main(), "full": table_full(), "switch": table_switch(),
             "tertile": table_tertile(), "inject": table_inject(), "cost": table_cost()}
    out.write_text("".join(f"% ---- table: {k} (generated by scripts/make_results_figures.py)\n{v}\n\n"
                           for k, v in parts.items()))
    print("wrote figures/results_*.pdf and", out.relative_to(ROOT))

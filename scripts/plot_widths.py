"""Plot test MSE and outlier response after running compare_widths.py."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
COLORS = {"128": "#00796b", "64": "#2859ac", "32": "#bc4b19"}
MARKERS = {"128": "s", "64": "o", "32": "^"}
GRAY = "#455466"


def plot_main(ax):
    with (ROOT / "reports/width_comparison.csv").open() as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: int(row["width"]))

    ax.set_title("A   Main test error vs. width 128", loc="left", pad=13)
    ax.set_ylabel("Relative increase in state MSE", labelpad=6)
    ax.axhline(0, color=GRAY, ls="--", lw=.9)
    ax.set_xlim(-.42, len(rows) - .58)
    labels = [f"Width {r['width']}\n{int(r['parameters']):,} params" for r in rows]
    ax.set_xticks(range(len(rows)), labels)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    top = max(float(r["upper_95_pct"]) for r in rows)
    ax.set_ylim(-.085 * top, 1.25 * top)

    # The paired intervals can extend different distances above and below the point.
    for i, row in enumerate(rows):
        width = row["width"]
        mean = float(row["change_vs_128_pct"])
        low = float(row["lower_95_pct"])
        high = float(row["upper_95_pct"])
        ax.errorbar(i, mean, yerr=[[mean - low], [high - mean]], color=COLORS[width],
                    fmt=MARKERS[width], lw=1.5, ms=6, capsize=5)
        label = "Baseline" if width == "128" else f"{mean:+.2f}%"
        ax.annotate(label, (i, high), xytext=(0, 7), textcoords="offset points",
                    ha="center", weight="bold", color=COLORS[width],
                    bbox=dict(facecolor="white", edgecolor="none", pad=.4))


def plot_outliers(ax):
    with (ROOT / "reports/width_injections.csv").open() as file:
        rows = list(csv.DictReader(file))
    report = json.loads((ROOT / "reports/benchmark_results.json").read_text())
    reference = next(b for b in report["benchmarks"] if b["dataset"] == "inject_nu3.npz")
    bayes = reference["bayesian"]["rows"]

    # Use the heaviest tails and the same eleven steps for each method.
    ax.set_title("B   Outlier response at ν = 3", loc="left", pad=13)
    ax.set_ylabel("State MSE over steps 30–40", labelpad=6)
    for width in ("32", "64", "128"):
        subset = [r for r in rows if r["width"] == width and r["nu"] == "3"]
        amplitudes = [float(r["amplitude"]) for r in subset]
        scores = [float(r["response_mse"]) for r in subset]
        ax.plot(amplitudes, scores, label=f"Width {width}", color=COLORS[width],
                lw=1.6, marker=MARKERS[width], ms=4)
    ax.plot([r["amplitude"] for r in bayes], [r["response_mse"] for r in bayes],
            color=GRAY, lw=1.4, ls="--", label="Bayesian")
    ax.set_xticks([0, 2, 5, 10, 15, 20])
    ax.set_xlabel("Injected outlier size (standard deviations)", labelpad=5)
    ax.legend(ncol=2, loc="upper left", columnspacing=1.3, fontsize=8.1, frameon=False)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + .27 * (high - low))


def main():
    plt.rcParams.update({
        "font.size": 9.5, "text.color": "#162638", "axes.titlecolor": "#162638",
        "axes.labelcolor": "#23394e", "axes.titleweight": "bold", "axes.titlesize": 10.5,
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
        "axes.edgecolor": "#c8d4db", "pdf.fonttype": 42, "xtick.color": GRAY, "ytick.color": GRAY,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.55), layout="constrained")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe3ea", lw=.7)
        ax.tick_params(length=0, pad=4)
    plot_main(axes[0])
    plot_outliers(axes[1])
    for suffix in ["pdf", "png"]:
        fig.savefig(ROOT / "figures" / f"transformer_width.{suffix}", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()

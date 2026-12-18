"""Compare the four-layer transformer widths using their saved predictions."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import generator
from src.transformer import FilterTransformer


WIDTHS = (128, 64, 32)
NOISE = ("inf", "3", "5", "10")


def predictions(width, name, batch):
    # The original model used the shorter directory name.
    folder = "tf_L4" if width == 128 else f"tf_L4_d{width}"
    output = generator.load(ROOT / "results" / folder / name)
    state = output["x_hat"]
    mode = output["p_b"]
    expected = batch["y"].shape
    if "a_grid" in batch:
        expected = (len(batch["a_grid"]), *expected)
    if state.shape != (*expected, 2) or mode.shape != expected:
        raise ValueError(f"Unexpected prediction shape for {folder}/{name}")
    if not np.isfinite(state).all() or not np.all((mode >= 0) & (mode <= 1)):
        raise ValueError(f"Invalid predictions for {folder}/{name}")
    return state, mode


def state_error(state, batch):
    # Index 0 of the prediction estimates x_1. Sum over the two coordinates.
    difference = state - batch["x"][:, 1:]
    return np.square(difference).sum(axis=-1)


def switch_window(batch, length=5):
    # Keep the switch step and the next four. tau = -1 means no switch.
    time = np.arange(1, batch["y"].shape[1] + 1)
    tau = batch["tau"][:, None]
    return (tau > 0) & (time >= tau) & (time < tau + length)


def relative_change(errors, draws=2000):
    """Paired bootstrap of MSE change relative to the first model, in percent."""
    # Shape is (noise setting, sequence, model). Time is already averaged out.
    rng = np.random.default_rng(4810)
    sampled = np.zeros((draws, errors.shape[2]))
    for group in errors:
        # Keep each noise setting equally represented. Use the same rows for all widths.
        size = len(group)
        for start in range(0, draws, 50):
            count = min(50, draws - start)
            rows = rng.integers(0, size, (count, size))
            sampled[start:start + count] += group[rows].mean(axis=1)

    means = errors.mean(axis=(0, 1))
    change = 100 * (means / means[0] - 1)
    changes = 100 * (sampled / sampled[:, :1] - 1)
    low, high = np.percentile(changes, [2.5, 97.5], axis=0)
    return change, low, high


def score_main(width):
    model = FilterTransformer(n_layers=4, d_model=width, n_heads=4)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    validation = generator.load(ROOT / "data/val/val.npz")
    state, _ = predictions(width, "val.npz", validation)
    row = dict(width=width, parameters=params, val_mse=state_error(state, validation).mean())

    sequences = []
    correct = []
    switched = []
    for noise in NOISE:
        name = f"main_nu{noise}.npz"
        batch = generator.load(ROOT / "data/test" / name)
        state, prob = predictions(width, name, batch)
        errors = state_error(state, batch)
        row[f"mse_nu{noise}"] = errors.mean()
        sequences.append(errors.mean(axis=1))
        correct.append((prob >= 0.5) == batch["s"])
        switched.append(errors[switch_window(batch)])

    row["main_mse"] = np.mean(sequences)
    row["mode_accuracy"] = np.mean(correct)
    row["first_five_after_switch_mse"] = np.concatenate(switched).mean()
    return row, np.stack(sequences)


def score_injections(width):
    # Each amplitude changes only y at t=30. Use the report's inclusive window.
    rows = []
    for noise in NOISE:
        name = f"inject_nu{noise}.npz"
        batch = generator.load(ROOT / "data/test" / name)
        state, prob = predictions(width, name, batch)
        t = int(batch["t_o"]) - 1
        for values in (state, prob):
            if not np.allclose(values[:, :, :t], values[0, :, :t], atol=1e-6, rtol=0):
                raise ValueError(f"Future observation changed earlier estimates in {name}")
        errors = state_error(state, batch)
        window = errors[:, :, t:t + 11].mean(axis=(1, 2))
        shift = np.linalg.norm(state[:, :, t] - state[0, :, t], axis=-1)
        for i, amplitude in enumerate(batch["a_grid"]):
            rows.append(dict(width=width, nu=noise, amplitude=float(amplitude),
                             mse=errors[i].mean(), response_mse=window[i],
                             excess_response_mse=window[i] - window[0],
                             mean_state_shift=shift[i].mean()))
    return rows


def save_table(name, rows):
    with (ROOT / "reports" / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bayesian_mse():
    # The reference scores are valid for the original trajectories only.
    report = json.loads((ROOT / "reports/benchmark_results.json").read_text())
    references = {b["dataset"]: b["bayesian"] for b in report["benchmarks"]}
    scores = []
    for noise in NOISE:
        name = f"main_nu{noise}.npz"
        path = ROOT / "data/test" / name
        if sha256(path.read_bytes()).hexdigest() != references[name]["source_sha256"]:
            raise ValueError(f"{name} differs from the Bayesian benchmark")
        scores.append(references[name]["rows"][0]["mse"])
    return np.mean(scores)


def main():
    reference = bayesian_mse()

    scores = []
    paired = []
    injections = []
    for width in WIDTHS:
        row, errors = score_main(width)
        scores.append(row)
        paired.append(errors)
        injections.extend(score_injections(width))

    change, low, high = relative_change(np.stack(paired, axis=-1))
    for i, row in enumerate(scores):
        row["gap_vs_bayesian_pct"] = 100 * (row["main_mse"] / reference - 1)
        row["change_vs_128_pct"] = change[i]
        row["lower_95_pct"] = low[i]
        row["upper_95_pct"] = high[i]
        print(row)

    save_table("width_comparison.csv", scores)
    save_table("width_injections.csv", injections)


if __name__ == "__main__":
    main()

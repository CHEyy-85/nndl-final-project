"""Score a transformer checkpoint on validation data. Test export is opt-in."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import generator, training  # noqa: E402


def gaussian_reference(batch):
    """Exact state estimate for the Gaussian experiment with no switches."""
    # Even here we do not know which of the two dynamics matrices is active.
    # Run a Kalman filter for each possibility, starting with equal odds.
    A = batch["A"]
    c = batch["c"][:, None, :, None]  # column vector shared by both modes
    c_transpose = c.swapaxes(-2, -1)
    A_transpose = A.swapaxes(-2, -1)
    process_noise = batch["q"] * np.eye(2)
    observations = batch["y"]
    size, steps = observations.shape
    mean = np.zeros((size, 2, 2, 1))  # sequence, mode, state coordinate, column
    covariance = np.eye(2)
    log_weights = np.zeros((size, 2))
    estimates = np.empty((size, steps, 2))

    for k in range(steps):
        # Predict x_t and the distribution of y_t under each mode.
        mean = A @ mean
        covariance = A @ covariance @ A_transpose + process_noise
        projected = covariance @ c
        predicted_y = c_transpose @ mean
        variance = c_transpose @ projected + batch["r"]
        observed_y = observations[:, k].reshape(size, 1, 1, 1)
        residual = observed_y - predicted_y

        # A mode gets more weight if it predicted this observation well.
        log_likelihood = -0.5 * (np.log(variance) + residual**2 / variance)
        log_weights += log_likelihood[:, :, 0, 0]
        log_weights -= np.logaddexp.reduce(log_weights, axis=1, keepdims=True)
        weights = np.exp(log_weights)

        # Update both filters, then average their estimates using the new weights.
        gain = projected / variance
        mean = mean + gain * residual
        covariance = covariance - gain @ projected.swapaxes(-2, -1)
        weighted_means = weights[:, :, None] * mean[..., 0]
        estimates[:, k] = weighted_means.sum(axis=1)
    return estimates


def predict_batches(model, batch, observations, batch_size):
    # Slice only the four observed fields so no true labels can enter the model.
    states = []
    probabilities = []
    for start in range(0, len(observations), batch_size):
        rows = slice(start, start + batch_size)
        inputs = {key: batch[key][rows] for key in ("A", "c", "u")}
        inputs["y"] = observations[rows]
        prediction = model.predict(inputs)
        states.append(prediction["x_hat"])
        probabilities.append(prediction["p_b"])
    return np.concatenate(states), np.concatenate(probabilities)


def export_file(model, source, destination, batch_size):
    batch = generator.load(source)
    device = next(model.parameters()).device
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    timing_info = f"{name}, batch_size={batch_size}"

    # model.predict copies results back to CPU before returning, including on GPU.
    start = time.perf_counter()
    if "a_grid" in batch:
        # Start every injection from the original y so that amplitudes don't add up.
        states = []
        probabilities = []
        for amplitude in batch["a_grid"]:
            y = generator.inject(batch["y"], amplitude, int(batch["t_o"]), float(batch["r"]))
            x_hat, p_b = predict_batches(model, batch, y, batch_size)
            states.append(x_hat)
            probabilities.append(p_b)
        x_hat = np.stack(states)
        p_b = np.stack(probabilities)
    else:
        x_hat, p_b = predict_batches(model, batch, batch["y"], batch_size)
    seconds = time.perf_counter() - start
    np.savez(destination, x_hat=x_hat, p_b=p_b, seconds=seconds, device=timing_info)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to best.pt or last.pt")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--export-dir", type=Path, help="Also write predictions for all test files")
    parser.add_argument("--include-val", action="store_true",
                        help="Include the shared val.npz in a full-model benchmark export")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.include_val and args.export_dir is None:
        parser.error("--include-val requires --export-dir")

    device = training.choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = training.build_model(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    setting = config["setting"]
    if args.include_val and setting != "full":
        parser.error("Only full runs use the shared val.npz for validation")
    batch = training.validation_batch(setting)
    tensors = training.batch_tensors(batch, device)
    mse, bce = training.validate(model, tensors, args.batch_size)
    print(f"{setting} | step {checkpoint['step']} | validation MSE {mse:.6f} | BCE {bce:.6f}")
    if setting == "gaussian-no-switch":
        errors = gaussian_reference(batch) - batch["x"][:, 1:]
        reference_mse = np.square(errors).sum(axis=-1).mean()
        gap = mse / reference_mse - 1
        print(f"Two-mode Kalman MSE {reference_mse:.6f} | relative MSE gap {gap:+.2%}")

    if args.export_dir is not None:
        sources = sorted((ROOT / "data/test").glob("*.npz"))
        if not sources:
            parser.error("No test files found. Use the full repository for exports.")
        # The benchmark table scores the eight test files and validation separately.
        if args.include_val:
            sources.append(ROOT / "data/val/val.npz")
        args.export_dir.mkdir(parents=True, exist_ok=False)
        for source in sources:
            destination = args.export_dir / source.name
            export_file(model, source, destination, args.batch_size)
            print(f"Wrote {destination}")


if __name__ == "__main__":
    main()

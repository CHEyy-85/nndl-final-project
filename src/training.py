"""Data, loss and validation helpers for the transformer experiments."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src import generator
from src.transformer import FilterTransformer


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("gaussian-no-switch", "gaussian", "full")
GRID_NU = {"nu3": 3.0, "nu5": 5.0, "nu10": 10.0, "nuinf": np.inf}


def choose_device(requested):
    """Prefer the RTX on Windows and the Apple GPU on a Mac."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this Python environment")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this Python environment")
    return torch.device(requested)


def build_model(config, device):
    # Use the same architecture when starting, resuming or evaluating a run.
    model = FilterTransformer(
        n_layers=config["layers"],
        d_model=config["d_model"],
        n_heads=config["heads"],
    )
    return model.to(device)


def sample_batch(setting, size, rng):
    """Pass the training RNG through to generate so we can save its state."""
    if setting == "gaussian-no-switch":
        return generator.generate(size, rng, nu=np.inf, switch="none")
    if setting == "gaussian":
        return generator.generate(size, rng, nu=np.inf)
    if setting == "full":
        return generator.generate(size, rng)
    raise ValueError(f"Unknown training setting {setting!r}")


def validation_batch(setting):
    # Use the shared validation file for the final experiment. For the two
    # Gaussian checks, use independent seeds and match the training distribution.
    if setting == "full":
        return generator.load(ROOT / "data/val/val.npz")
    seed = 3001 if setting == "gaussian-no-switch" else 3002
    return sample_batch(setting, 2000, seed)


def batch_tensors(batch, device):
    # make_tokens only uses y, A, c and 1/nu. The labels stay separate.
    tokens = generator.make_tokens(batch)
    inputs = torch.from_numpy(tokens)

    # Skip x_0 to line up y_1 with x_1. Convert float64 to float32 before
    # transferring to the Apple GPU, which does not support float64.
    states = torch.from_numpy(batch["x"][:, 1:]).float()
    modes = torch.from_numpy(batch["s"]).float()
    return inputs.to(device), states.to(device), modes.to(device)


def validation_grid(device, size=1000):
    """Hold each noise level fixed while still drawing switches from the prior."""
    grid = {}
    for seed, (name, nu) in enumerate(GRID_NU.items(), start=3201):
        # Separate seeds keep these diagnostics independent of training and test data.
        batch = generator.generate(size, seed, nu=nu)
        tensors = batch_tensors(batch, device)

        # tau uses 1-based time. Select the first five observations in the new mode.
        t = np.arange(1, generator.T + 1)
        tau = batch["tau"][:, None]
        after_switch = (tau > 0) & (t >= tau) & (t < tau + 5)
        grid[name] = (tensors, torch.from_numpy(after_switch).to(device))
    return grid


@torch.inference_mode()
def score_grid(model, grid, batch_size=256):
    """Log state error for each noise level and directly after real switches."""
    was_training = model.training
    model.eval()
    metrics = {}
    for name, (tensors, after_switch) in grid.items():
        inputs, states, _ = tensors
        errors = []
        for start in range(0, len(inputs), batch_size):
            rows = slice(start, start + batch_size)
            x_hat, _ = model(inputs[rows])
            squared_distance = (x_hat - states[rows]).square().sum(dim=-1)
            errors.append(squared_distance)
        distances = torch.cat(errors)
        metrics[f"mse_{name}"] = distances.mean().item()
        metrics[f"mse_{name}_switch5"] = distances[after_switch].mean().item()
    model.train(was_training)
    return metrics


def loss_terms(x_hat, logits, states, modes):
    # Sum over the two coordinates first. A plain MSELoss would halve this term.
    errors = x_hat.float() - states
    squared_distances = errors.square().sum(dim=-1)
    state_mse = squared_distances.mean()

    # The mode labels are 0 for a and 1 for b. This loss includes the sigmoid.
    mode_bce = F.binary_cross_entropy_with_logits(logits.float(), modes)
    return state_mse, mode_bce


def learning_rate(step, peak_lr, warmup, steps):
    """Use 1-based optimizer steps so the schedule can restart from a checkpoint."""
    if step <= warmup:
        return peak_lr * step / warmup

    # Start the cosine at the peak. Reach zero just after the final update.
    peak_step = max(1, warmup)
    progress = (step - peak_step) / (steps + 1 - peak_step)
    scale = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * scale


@torch.inference_mode()
def validate(model, tensors, batch_size=256):
    """Measure both losses in float32 on a fixed set of sequences."""
    inputs, states, modes = tensors
    count = len(inputs)
    totals = torch.zeros(2, device=inputs.device)
    was_training = model.training
    model.eval()

    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        x_hat, logits = model(inputs[start:end])
        mse, bce = loss_terms(x_hat, logits, states[start:end], modes[start:end])

        # The final batch can be smaller. Give each sequence equal weight.
        totals += torch.stack([mse, bce]) * (end - start)

    model.train(was_training)
    averages = totals / count
    return averages.tolist()

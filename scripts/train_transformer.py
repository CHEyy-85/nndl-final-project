"""Train the filter from the repo root, e.g. python scripts/train_transformer.py runs/pilot."""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import generator, training  # noqa: E402


# The architecture and optimizer follow Section 7 of the outline.
DEFAULTS = {
    "setting": "full",
    "overfit": False,
    "steps": 50_000,
    "batch_size": 256,
    "layers": 4,
    "d_model": 128,
    "heads": 4,
    "lr": 3e-4,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "mode_weight": 0.1,
    "val_every": 1000,
    "val_grid": False,
    "save_at": [],
    "seed": generator.TRAIN_SEED_MIN,
}


def parse_args(argv=None):
    # Keep track of which options were explicitly supplied when resuming.
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("run_dir", type=Path, help="Directory for this run's metrics and weights")
    parser.add_argument("--resume", action="store_true", default=False, help="Continue from last.pt")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--setting", choices=training.SETTINGS, help="Defaults to full")
    parser.add_argument("--overfit", action="store_true", help="Reuse one batch for debugging")
    parser.add_argument("--steps", type=int, help="Total optimizer updates (default 50000)")
    parser.add_argument("--batch-size", type=int, help="Sequences per step (default 256)")
    parser.add_argument("--layers", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--lr", type=float, help="Peak learning rate (default 0.0003)")
    parser.add_argument("--warmup", type=int, help="Warmup steps (default 10%% of run, up to 1000)")
    parser.add_argument("--val-every", type=int, help="Validate and save every N steps (default 1000)")
    parser.add_argument("--val-grid", action="store_true", help="Track four fixed noise levels on full runs")
    parser.add_argument("--save-at", type=int, nargs="+", help="Keep extra model snapshots at these validation steps")
    parser.add_argument("--seed", type=int, help="Training seed (at least 10000)")
    return parser.parse_args(argv)


def new_config(options):
    config = {**DEFAULTS, **options}
    # Short pilots still need time to train after warmup.
    steps = config["steps"]
    config.setdefault("warmup", min(1000, steps // 10))
    for name in ("steps", "batch_size", "val_every", "layers", "d_model", "heads"):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if config["d_model"] % config["heads"]:
        raise ValueError("d_model must be divisible by heads")
    if config["seed"] < generator.TRAIN_SEED_MIN:
        raise ValueError("Training seeds must be at least 10000")
    if not 0 <= config["warmup"] < steps:
        raise ValueError("warmup must be between 0 and steps - 1")
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise ValueError("lr must be finite and positive")
    if config["val_grid"] and config["setting"] != "full":
        raise ValueError("--val-grid is for the full training distribution")
    for step in config["save_at"]:
        if not 1 <= step <= steps or (step != steps and step % config["val_every"]):
            raise ValueError(f"Snapshot step {step} must fall on a validation step or the final step")
    return config


def train_step(model, optimizer, tensors, config, use_bf16):
    inputs, states, modes = tensors
    optimizer.zero_grad(set_to_none=True)

    # On the RTX, let PyTorch run the large matrix multiplies in bfloat16.
    # Keep model weights, the loss calculation and the optimizer in float32.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        x_hat, logits = model(inputs)
    mse, bce = training.loss_terms(x_hat, logits, states, modes)
    loss = mse + config["mode_weight"] * bce
    loss.backward()

    # clip_grad_norm_ returns the norm before clipping.
    norm = nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
    optimizer.step()
    return torch.stack([loss.detach(), mse.detach(), bce.detach(), norm])


def save_checkpoint(path, checkpoint):
    # Finish writing the new file before replacing the previous checkpoint.
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def save_progress(run_dir, model, optimizer, config, rng, history):
    # Pick the best checkpoint by state MSE, our main evaluation metric.
    current = history[-1]
    best = min(history, key=lambda row: row["val_mse"])
    checkpoint = {
        "model": model.state_dict(),
        "config": config,
        "step": current["step"],
        "val_mse": current["val_mse"],
    }
    if current["step"] == best["step"]:
        save_checkpoint(run_dir / "best.pt", checkpoint)
    if current["step"] in config.get("save_at", []):
        # Save the exact weights at each budget even if the previous step scored better.
        save_checkpoint(run_dir / f"step_{current['step']}.pt", checkpoint)

    # Only the latest checkpoint needs the extra information for resuming.
    checkpoint["optimizer"] = optimizer.state_dict()
    checkpoint["rng"] = rng.bit_generator.state
    checkpoint["history"] = history
    save_checkpoint(run_dir / "last.pt", checkpoint)

    # Rebuild from the saved history so a restart never duplicates CSV rows.
    with (run_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=current.keys())
        writer.writeheader()
        writer.writerows(history)


def train(run_dir, config, device, use_bf16, checkpoint=None):
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    model = training.build_model(config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    setting = config["setting"]
    size = config["batch_size"]
    # Validation stays fixed no matter how many training batches we draw.
    validation = training.validation_batch(setting)
    val_tensors = training.batch_tensors(validation, device)
    grid = training.validation_grid(device) if config.get("val_grid") else None

    # For the memorization check, recreate the first batch even after a restart.
    if config["overfit"]:
        batch = training.sample_batch(setting, size, rng)
        tensors = training.batch_tensors(batch, device)

    history = []
    start_step = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["rng"]
        history = checkpoint["history"]
        start_step = checkpoint["step"]

    steps = config["steps"]
    precision = "bf16" if use_bf16 else "fp32"
    print(f"{setting} | {device} | {precision} | batch {size} | step {start_step}/{steps}")
    model.train()
    totals = torch.zeros(4, device=device)
    last_eval = start_step
    start_time = time.perf_counter()

    for step in range(start_step + 1, steps + 1):
        if not config["overfit"]:
            batch = training.sample_batch(setting, size, rng)
            tensors = training.batch_tensors(batch, device)

        lr = training.learning_rate(step, config["lr"], config["warmup"], steps)
        optimizer.param_groups[0]["lr"] = lr
        totals += train_step(model, optimizer, tensors, config, use_bf16)

        # Avoid waiting for the GPU after every update. Only transfer summaries.
        evaluate = step % config["val_every"] == 0 or step == steps
        if not evaluate and step != 1 and step % 100 != 0:
            continue

        updates = step - last_eval
        loss, mse, bce, norm = (totals / updates).tolist()
        if not math.isfinite(loss) or not math.isfinite(norm):
            raise FloatingPointError(f"Nonfinite training metrics at step {step}")
        elapsed = time.perf_counter() - start_time
        speed = updates * size / elapsed
        print(f"step {step}/{steps} | lr {lr:.2g} | loss {loss:.5f} | "
              f"MSE {mse:.5f} | BCE {bce:.5f} | grad {norm:.3f} | {speed:.0f} seq/s",
              flush=True)
        if not evaluate:
            continue

        val_mse, val_bce = training.validate(model, val_tensors)
        if not math.isfinite(val_mse) or not math.isfinite(val_bce):
            raise FloatingPointError(f"Nonfinite validation metrics at step {step}")
        print(f"  validation MSE {val_mse:.5f} | BCE {val_bce:.5f}", flush=True)
        row = {
            "step": step, "lr": lr, "train_loss": loss,
            "sequences": size if config["overfit"] else size * step,
            "train_mse": mse, "train_bce": bce, "grad_norm": norm,
            "val_mse": val_mse, "val_bce": val_bce,
            "sequences_per_second": speed, "device": str(device), "precision": precision,
        }
        # These extra scores never influence which step becomes best.pt.
        if grid is not None:
            scores = training.score_grid(model, grid)
            row.update(scores)
            print("  " + " | ".join(f"{key} {value:.5f}" for key, value in scores.items()), flush=True)
        history.append(row)
        save_progress(run_dir, model, optimizer, config, rng, history)
        totals.zero_()
        last_eval = step
        start_time = time.perf_counter()


def main(argv=None):
    options = vars(parse_args(argv))
    run_dir = options.pop("run_dir")
    device = training.choose_device(options.pop("device"))
    precision = options.pop("precision")
    supports_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if precision == "bf16" and not supports_bf16:
        raise ValueError("bf16 requires a compatible CUDA GPU")
    use_bf16 = supports_bf16 and precision != "fp32"

    checkpoint = None
    if options.pop("resume"):
        if options:
            raise ValueError("Resume restores the saved settings. Only device and precision can change.")
        checkpoint = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        config = checkpoint["config"]
    else:
        config = new_config(options)
        # Start in a new directory to avoid mixing results from different runs.
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    train(run_dir, config, device, use_bf16, checkpoint)


if __name__ == "__main__":
    main()

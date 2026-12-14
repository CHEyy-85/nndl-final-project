"""Check the training math and exercise checkpointing with tiny CPU models."""

import csv
import json
import math

import numpy as np
import pytest
import torch

from scripts import train_transformer as trainer
from src import generator, training
from src.transformer import FilterTransformer


def test_inputs_targets_and_loss():
    batch = generator.generate(3, 10_000)
    inputs, states, modes = training.batch_tensors(batch, "cpu")
    np.testing.assert_array_equal(inputs.numpy(), generator.make_tokens(batch))
    np.testing.assert_allclose(states.numpy(), batch["x"][:, 1:])
    np.testing.assert_array_equal(modes.numpy(), batch["s"])
    assert states.dtype == modes.dtype == torch.float32

    # A 3-4-5 displacement has squared length 25. Zero logits give equal odds.
    offset = torch.tensor([3.0, 4.0])
    logits = torch.zeros_like(modes)
    mse, bce = training.loss_terms(states + offset, logits, states, modes)
    assert mse.item() == pytest.approx(25.0)
    assert bce.item() == pytest.approx(math.log(2))


@pytest.mark.parametrize("setting", training.SETTINGS)
def test_validation_distribution(setting):
    batch = training.validation_batch(setting)
    assert len(batch["y"]) == 2000
    assert int(batch["seed"]) < generator.TRAIN_SEED_MIN
    if setting == "full":
        assert int(batch["seed"]) == 3000
        assert np.any(batch["u"] > 0)
    else:
        assert np.all(batch["u"] == 0)
    if setting == "gaussian-no-switch":
        assert np.all(batch["tau"] == -1)
        assert np.unique(batch["s"][:, 0]).size == 2
    else:
        assert np.any(batch["tau"] > 0)


def test_validation_weights_last_batch_by_size():
    model = FilterTransformer(n_layers=1, d_model=16)
    batch = generator.generate(5, 3001)
    tensors = training.batch_tensors(batch, "cpu")
    whole = training.validate(model, tensors, batch_size=5)
    split = training.validate(model, tensors, batch_size=2)
    assert split == pytest.approx(whole)
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())


def test_learning_rate():
    rates = [training.learning_rate(i, 1.0, 2, 5) for i in range(1, 6)]
    assert rates[:2] == pytest.approx([0.5, 1.0])
    assert rates[1] > rates[2] > rates[3] > rates[4] > 0
    assert training.learning_rate(1, 1.0, 0, 1) == 1.0


def test_reject_reserved_training_seeds():
    with pytest.raises(ValueError, match="seed"):
        trainer.new_config({"seed": 3000})


def test_validation_grid():
    grid = training.validation_grid("cpu", size=32)
    model = FilterTransformer(n_layers=1, d_model=16)
    scores = training.score_grid(model, grid, batch_size=7)
    assert model.training

    for seed, (name, nu) in enumerate(training.GRID_NU.items(), start=3201):
        batch = generator.generate(32, seed, nu=nu)
        (inputs, states, _), mask = grid[name]
        np.testing.assert_allclose(inputs[:, :, -1].numpy(), 1.0 / nu)
        # Compute the post-switch mean by explicitly indexing each true switch.
        errors = np.square(model.predict(batch)["x_hat"] - states.numpy()).sum(axis=2)
        after_switch = []
        for j, tau in enumerate(batch["tau"]):
            if tau > 0:
                after_switch.extend(errors[j, tau - 1:tau + 4])
        assert mask.sum().item() == len(after_switch)
        assert scores[f"mse_{name}"] == pytest.approx(errors.mean())
        assert scores[f"mse_{name}_switch5"] == pytest.approx(np.mean(after_switch))


def test_budget_snapshots(tmp_path):
    run_dir = tmp_path / "tiny_full"
    trainer.main([
        str(run_dir), "--setting", "full", "--device", "cpu",
        "--steps", "3", "--batch-size", "2", "--layers", "1", "--d-model", "16",
        "--val-every", "2", "--val-grid", "--save-at", "2", "3",
    ])
    with (run_dir / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["sequences"]) for row in rows] == [4, 6]
    for row in rows:
        path = run_dir / f"step_{row['step']}.pt"
        checkpoint = torch.load(path, weights_only=True)
        assert checkpoint["step"] == int(row["step"])
        assert checkpoint["val_mse"] == float(row["val_mse"])
        assert math.isfinite(float(row["mse_nu3_switch5"]))
    with pytest.raises(ValueError, match="validation step"):
        trainer.new_config({"save_at": [5555]})


@pytest.mark.parametrize("overfit", [False, True])
def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch, overfit):
    # Keep the fixture small. Run the same CLI and checkpoint code as a real job.
    def tiny_validation(setting):
        return training.sample_batch(setting, 5, 3001)

    monkeypatch.setattr(training, "validation_batch", tiny_validation)
    options = [
        "--device", "cpu", "--steps", "5", "--warmup", "2", "--val-every", "2",
        "--batch-size", "3", "--layers", "1", "--d-model", "16",
    ]
    if overfit:
        options.append("--overfit")
    complete = tmp_path / "complete"
    restarted = tmp_path / "restarted"
    trainer.main([str(complete), *options])

    # Simulate stopping the process after the first validation checkpoint.
    save_progress = trainer.save_progress

    def save_then_stop(*args):
        save_progress(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_progress", save_then_stop)
        with pytest.raises(KeyboardInterrupt):
            trainer.main([str(restarted), *options])
    trainer.main([str(restarted), "--resume", "--device", "cpu"])

    expected = torch.load(complete / "last.pt", weights_only=True)
    actual = torch.load(restarted / "last.pt", weights_only=True)
    torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
    assert actual["rng"] == expected["rng"]
    assert actual["config"] == json.loads((restarted / "config.json").read_text())

    # The last step is saved even when it falls between validation intervals.
    with (restarted / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["step"]) for row in rows] == [2, 4, 5]
    best = torch.load(restarted / "best.pt", weights_only=True)
    assert best["val_mse"] == min(float(row["val_mse"]) for row in rows)
    for row in rows:
        expected_loss = float(row["train_mse"]) + 0.1 * float(row["train_bce"])
        assert float(row["train_loss"]) == pytest.approx(expected_loss)

    with pytest.raises(FileExistsError):
        trainer.main([str(restarted), *options])

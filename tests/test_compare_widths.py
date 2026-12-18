"""Small, deterministic checks of the paper's width comparison."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import compare_widths, eval_transformer
from src import generator, training


def test_state_error_and_switch_alignment():
    # The initial state must not contribute to the filtering error.
    x = np.zeros((2, 9, 2))
    x[:, 0] = 100
    batch = dict(x=x, y=np.zeros((2, 8)), tau=np.array([2, -1]))
    state = np.full((2, 8, 2), [3.0, 4.0])
    assert np.all(compare_widths.state_error(state, batch) == 25)
    mask = compare_widths.switch_window(batch)
    np.testing.assert_array_equal(np.flatnonzero(mask[0]), [1, 2, 3, 4, 5])
    assert not mask[1].any()


def test_bootstrap_preserves_pairs():
    # When every sequence has exactly 10% more error, every resample must too.
    values = np.arange(1, 25).reshape(4, 6)
    errors = np.stack([values, values * 1.1], axis=-1)
    for result in compare_widths.relative_change(errors, draws=57):
        np.testing.assert_allclose(result, [0, 10])


def test_export_includes_validation_on_request(tmp_path, monkeypatch):
    # Use tiny fixtures rather than the real training or test files.
    monkeypatch.setattr(eval_transformer, "ROOT", tmp_path)
    monkeypatch.setattr(training, "ROOT", tmp_path)
    for name in ("test", "val"):
        (tmp_path / "data" / name).mkdir(parents=True)
    val = generator.generate(3, 3000)
    generator.save(tmp_path / "data/val/val.npz", val)
    generator.save(tmp_path / "data/test/main.npz", generator.generate(2, 1001))

    config = dict(layers=4, d_model=32, heads=4, setting="full")
    model = training.build_model(config, torch.device("cpu")).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(dict(model=model.state_dict(), config=config, step=1), checkpoint)
    target = tmp_path / "out"
    args = [str(checkpoint), "--device", "cpu", "--export-dir", str(target)]
    eval_transformer.main(args + ["--include-val"])
    assert {p.name for p in target.iterdir()} == {"main.npz", "val.npz"}
    prediction = generator.load(target / "val.npz")
    np.testing.assert_allclose(prediction["x_hat"], model.predict(val)["x_hat"])

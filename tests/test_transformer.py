"""Checks for the causal filter. Run with python3.11 -m pytest tests -q."""

import numpy as np
import pytest
import torch

from src import generator
from src.transformer import FilterTransformer


@pytest.fixture(scope="module")
def model():
    # Use the same initial weights throughout so the checks are reproducible.
    torch.manual_seed(42)
    return FilterTransformer().eval()


@pytest.mark.parametrize("batch_size, steps", [(1, 1), (1, 60), (8, 60)])
@torch.no_grad()
def test_output_shapes(model, batch_size, steps):
    # Use actual training tokens to catch disagreements with the generator.
    tokens, batch = next(generator.train_stream(batch_size))
    prefix = torch.from_numpy(tokens[:, :steps])
    x_hat, mode_logits = model(prefix)

    # x includes the initial state x_0, so the first target starts at index 1.
    assert x_hat.shape == batch["x"][:, 1:steps + 1].shape
    assert mode_logits.shape == batch["s"][:, :steps].shape
    assert torch.isfinite(x_hat).all()
    assert torch.isfinite(mode_logits).all()


@pytest.mark.parametrize("cut", [1, 30, 59])
@torch.no_grad()
def test_future_observations_do_not_change_past_outputs(model, cut):
    tokens, _ = next(generator.train_stream(batch_size=4))
    original = torch.from_numpy(tokens)
    states, logits = model(original)

    # Change only the future y values. Keep the system parameters identical.
    changed = original.clone()
    changed[:, cut:, 0] += 10.0
    new_states, new_logits = model(changed)

    # Both heads must give the same answers through the last unchanged step.
    torch.testing.assert_close(new_states[:, :cut], states[:, :cut])
    torch.testing.assert_close(new_logits[:, :cut], logits[:, :cut])

    # Processing just the prefix should also match a single full-sequence pass.
    prefix_states, prefix_logits = model(original[:, :cut])
    torch.testing.assert_close(prefix_states, states[:, :cut])
    torch.testing.assert_close(prefix_logits, logits[:, :cut])


@torch.no_grad()
def test_predict_uses_only_observed_inputs(model):
    tokens, batch = next(generator.train_stream(batch_size=3))
    states, logits = model(torch.from_numpy(tokens))

    # Leave out the true states, modes, switch times and outlier labels.
    observed = {key: batch[key] for key in ("y", "A", "c", "u")}
    predictions = model.predict(observed)

    # The evaluation code expects probabilities, while forward returns logits.
    expected_p_b = torch.sigmoid(logits)
    np.testing.assert_allclose(predictions["x_hat"], states.numpy(), atol=1e-6)
    np.testing.assert_allclose(predictions["p_b"], expected_p_b.numpy(), atol=1e-6)

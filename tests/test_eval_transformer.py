"""Use synthetic fixtures to check evaluation without touching the test sets."""

import numpy as np
import torch

from scripts import eval_transformer as evaluation
from src import generator
from src.transformer import FilterTransformer


def test_gaussian_reference():
    batch = generator.generate(8, 3001, nu=np.inf, switch="none")
    estimates = evaluation.gaussian_reference(batch)

    # At t=1 each rotation maps the initial covariance to rho^2 I.
    # This gives a scalar Kalman gain along c and a closed form for the mixture.
    rho_squared = np.square(batch["A"][:, :, 0, :]).sum(axis=-1)
    prior = rho_squared + batch["q"]
    variance = prior + batch["r"]
    y = batch["y"][:, :1]
    likelihoods = np.exp(-0.5 * y**2 / variance) / np.sqrt(variance)
    weights = likelihoods / likelihoods.sum(axis=1, keepdims=True)
    gain = (weights * prior / variance).sum(axis=1, keepdims=True)
    expected = gain * y * batch["c"]
    np.testing.assert_allclose(estimates[:, 0], expected, atol=1e-12)

    # Changing the names of the modes cannot change the state estimate.
    swapped = dict(batch, A=batch["A"][:, ::-1])
    np.testing.assert_allclose(evaluation.gaussian_reference(swapped), estimates, atol=1e-12)
    changed = dict(batch, y=generator.inject(batch["y"], 20, t_o=30))
    new_estimates = evaluation.gaussian_reference(changed)
    np.testing.assert_allclose(new_estimates[:, :29], estimates[:, :29])


def test_prediction_files(tmp_path):
    torch.manual_seed(42)
    model = FilterTransformer(n_layers=1, d_model=16).eval()
    batch = generator.generate(5, 3001, switch="none")
    source = tmp_path / "data.npz"
    destination = tmp_path / "predictions.npz"

    # Split five sequences into batches of 3 and 2 to check the row order.
    generator.save(source, batch)
    evaluation.export_file(model, source, destination, batch_size=3)
    main = generator.load(destination)
    assert main["x_hat"].shape == (5, 60, 2)
    assert main["p_b"].shape == (5, 60)
    assert main["seconds"] > 0
    assert "cpu" in str(main["device"])

    # Every amplitude starts from the same observations, including a=0.
    amplitudes = np.array([0, 3, 10])
    generator.save(source, batch, t_o=30, a_grid=amplitudes)
    evaluation.export_file(model, source, destination, batch_size=3)
    injected = generator.load(destination)
    for key in ("x_hat", "p_b"):
        assert injected[key].shape == (3, *main[key].shape)
        np.testing.assert_allclose(injected[key][0], main[key])
    for i, amplitude in enumerate(amplitudes):
        y = generator.inject(batch["y"], amplitude, t_o=30)
        expected = model.predict(dict(batch, y=y))
        for key in ("x_hat", "p_b"):
            np.testing.assert_allclose(injected[key][i], expected[key], atol=1e-6)

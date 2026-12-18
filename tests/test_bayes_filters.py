"""Numerical/formulation checks only: no benchmark loss evaluation.

Run: python -m unittest discover -s tests -p 'test_bayes_filters.py' -v
"""

import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm, t as student_t

from src.bayes_filters import (ConvergenceError, GridConfig, SwitchPrior,
                               density_grid_filter, gaussian_history_filter,
                               measurement_logpdf, student_update_gaussian_prior,
                               verified_density_filter)
from scripts.predict_benchmarks import (benchmark_paths, predict_public_batch,
                                        read_inputs)


A = np.array([[[0.86, -0.2], [0.2, 0.86]], [[0.55, -0.6], [0.6, 0.55]]])
C = np.array([np.cos(0.4), np.sin(0.4)])
Y = np.array([0.2, -0.1, 0.8, -0.4, 0.3, 0.1])


def batch_gaussian_condition(y, matrices, c, q, r, m0, P0):
    """Independent reference: condition a single joint multivariate normal.

    Constructs cross-time covariances directly; does not run a Kalman filter.
    """
    T = len(y)
    means = np.zeros((T + 1, 2))
    covariance = np.zeros((T + 1, T + 1, 2, 2))
    means[0], covariance[0, 0] = m0, P0
    for i in range(1, T + 1):
        matrix = matrices[i - 1]
        means[i] = matrix @ means[i - 1]
        covariance[i, i] = matrix @ covariance[i - 1, i - 1] @ matrix.T + q * np.eye(2)
        for j in range(i):
            covariance[i, j] = matrix @ covariance[i - 1, j]
            covariance[j, i] = covariance[i, j].T
    obs_covariance = np.empty((T, T))
    for i in range(T):
        for j in range(T):
            obs_covariance[i, j] = c @ covariance[i + 1, j + 1] @ c + (r if i == j else 0)
    obs_mean = means[1:] @ c
    cross = np.column_stack([covariance[T, j + 1] @ c for j in range(T)])
    mean = means[T] + cross @ np.linalg.solve(obs_covariance, y - obs_mean)
    posterior_covariance = covariance[T, T] - cross @ np.linalg.solve(obs_covariance, cross.T)
    log_evidence = multivariate_normal.logpdf(y, mean=obs_mean, cov=obs_covariance)
    return mean, posterior_covariance, log_evidence


class PriorTests(unittest.TestCase):
    def test_uniform_event_prior_and_hazard(self):
        for p in [0, 0.25, 0.5, 1]:
            prior = SwitchPrior(p, 2, 4, 1)
            survival = 1.0
            for time in range(1, 7):
                event_probability = survival * prior.hazard(time)
                self.assertAlmostEqual(event_probability, p / 3 if 2 <= time <= 4 else 0)
                survival *= 1 - prior.hazard(time)
            self.assertAlmostEqual(survival, 1 - p)
            self.assertAlmostEqual(prior.histories()[2].sum(), 1)

    def test_history_counts_and_invalid_priors(self):
        self.assertEqual(len(SwitchPrior().histories()[0]), 64)
        self.assertEqual(len(SwitchPrior(start_a=1).histories()[0]), 32)
        self.assertEqual(len(SwitchPrior(0, start_a=1).histories()[0]), 1)
        for kwargs in [dict(probability=1.1), dict(start_a=-0.1), dict(first=0),
                       dict(first=4, last=3), dict(first=1.5), dict(first=2.0),
                       dict(last=np.inf), dict(probability=np.nan)]:
            with self.assertRaises(ValueError):
                SwitchPrior(**kwargs)
        for points in [True, 4, 21.0, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                GridConfig(points=points)


class GaussianTests(unittest.TestCase):
    def test_exact_mixture_against_joint_gaussian_conditioning(self):
        m0, P0 = np.array([0.1, -0.2]), np.array([[0.9, 0.1], [0.1, 0.7]])
        for start_a in [0, 0.35, 1]:
            prior = SwitchPrior(0.65, 2, 4, start_a)
            result = gaussian_history_filter(Y[:4], A, C, prior=prior, m0=m0, P0=P0,
                                             keep_history_weights=True)
            starts, times, initial_weights = prior.histories()
            previous_evidence = 0.0
            for length in range(1, 5):
                means, covariances, log_weights, modes, switched = [], [], [], [], []
                for start, time, weight in zip(starts, times, initial_weights):
                    has_switched = (time > 0) & (np.arange(1, length + 1) >= time)
                    path = np.where(has_switched, 1 - start, start)
                    mean, covariance, evidence = batch_gaussian_condition(
                        Y[:length], A[path], C, 0.05, 0.1, m0, P0)
                    means.append(mean)
                    covariances.append(covariance)
                    log_weights.append(np.log(weight) + evidence)
                    modes.append(path[-1])
                    switched.append(has_switched[-1])
                normalizer = logsumexp(log_weights)
                weights = np.exp(np.array(log_weights) - normalizer)
                means = np.array(means)
                mean = weights @ means
                covariance = sum(w * (cov + np.outer(m - mean, m - mean))
                                 for w, m, cov in zip(weights, means, covariances))
                k = length - 1
                assert_allclose(result.x_hat[k], mean, atol=1e-12)
                assert_allclose(result.P[k], covariance, atol=1e-12)
                assert_allclose(result.diagnostics["history_weights"][k], weights, atol=1e-12)
                self.assertAlmostEqual(result.p_b[k], weights[np.array(modes) == 1].sum())
                self.assertAlmostEqual(result.p_switched[k], weights[np.array(switched)].sum())
                self.assertAlmostEqual(result.log_predictive[k], normalizer - previous_evidence)
                previous_evidence = normalizer

    def test_switch_indexing_and_identical_matrices(self):
        deterministic = SwitchPrior(1, 3, 3, 1)
        result = gaussian_history_filter(Y, A, C, prior=deterministic)
        assert_allclose(result.p_b, [0, 0, 1, 1, 1, 1])
        assert_allclose(result.p_switched, result.p_b)
        before = gaussian_history_filter(Y, A, C, prior=SwitchPrior(0, start_a=1))
        assert_allclose(result.x_hat[:2], before.x_hat[:2])
        identical = np.stack([A[0], A[0]])
        prior = SwitchPrior(0.3, 2, 4, 0.7)
        same = gaussian_history_filter(Y, identical, C, prior=prior, keep_history_weights=True)
        expected = np.broadcast_to(prior.histories()[2], same.diagnostics["history_weights"].shape)
        assert_allclose(same.diagnostics["history_weights"], expected)

    def test_causality_and_covariance(self):
        changed = Y.copy()
        changed[3:] += 20
        a = gaussian_history_filter(Y, A, C, prior=SwitchPrior(0.5, 2, 4))
        b = gaussian_history_filter(changed, A, C, prior=SwitchPrior(0.5, 2, 4))
        assert_allclose(a.x_hat[:3], b.x_hat[:3])
        assert_allclose(a.x_pred[:4], b.x_pred[:4])
        self.assertGreaterEqual(np.linalg.eigvalsh(a.P).min(), -1e-12)


class StudentTests(unittest.TestCase):
    def test_density_scale_matches_scipy(self):
        e = np.array([-100, -2, 0, 0.1, 3, 100])
        for nu in [3, 5, 10, 1e4]:
            expected = student_t.logpdf(e, nu, scale=np.sqrt(0.1 * (nu - 2) / nu))
            assert_allclose(measurement_logpdf(e, nu, 0.1), expected, atol=2e-11)
        assert_allclose(measurement_logpdf(e, np.inf, 0.1), norm.logpdf(e, scale=np.sqrt(0.1)))
        self.assertTrue(np.isfinite(measurement_logpdf(1e200, 3, 0.1)))

    def test_single_update_quadrature_and_outlier_rejection(self):
        m, P = np.array([0.1, -0.2]), np.array([[0.6, 0.1], [0.1, 0.4]])
        zero_mean, _, _ = student_update_gaussian_prior(m, P, C @ m, C, 3)
        assert_allclose(zero_mean, m, atol=1e-12)
        extreme_mean, extreme_P, _ = student_update_gaussian_prior(m, P, 1e5, C, 3)
        assert_allclose(extreme_mean, m, atol=3e-5)
        assert_allclose(extreme_P, P, atol=1e-8)
        normal_mean, normal_P, _ = student_update_gaussian_prior(m, P, 2, C, np.inf)
        Pc, S = P @ C, C @ P @ C + 0.1
        assert_allclose(normal_mean, m + Pc * (2 - C @ m) / S)
        assert_allclose(normal_P, P - np.outer(Pc, Pc) / S)

    def test_grid_gaussian_limit(self):
        prior = SwitchPrior(0.4, 2, 4, 0.5)
        exact = gaussian_history_filter(Y[:5], A, C, prior=prior)
        grid = density_grid_filter(Y[:5], A, C, np.inf, prior=prior,
                                   config=GridConfig(51, 5))
        assert_allclose(grid.x_hat, exact.x_hat, atol=2e-5)
        assert_allclose(grid.P, exact.P, atol=2e-5)
        assert_allclose(grid.p_b, exact.p_b, atol=2e-5)
        assert_allclose(grid.p_switched, exact.p_switched, atol=2e-5)
        assert_allclose(grid.log_predictive, exact.log_predictive, atol=2e-5)

    def test_grid_one_step_against_independent_projection_integral(self):
        prior = SwitchPrior(0, start_a=1)
        P_pred = A[0] @ A[0].T + 0.05 * np.eye(2)
        for nu in [3, 5, 10]:
            mean, covariance, info = student_update_gaussian_prior(np.zeros(2), P_pred, 1.7, C, nu)
            grid = density_grid_filter([1.7], A, C, nu, prior=prior, config=GridConfig(81, 6))
            assert_allclose(grid.x_hat[0], mean, atol=2e-6)
            assert_allclose(grid.P[0], covariance, atol=2e-6)
            self.assertAlmostEqual(grid.log_predictive[0], info["log_evidence"], places=5)

    def test_four_density_recursion_matches_explicit_history_grid(self):
        # Independent finite-grid enumeration, with dense Gaussian kernels.
        config = GridConfig(21, 4, transition_tail=1e-14)
        dx = 8 / 21
        axis = -4 + dx * (np.arange(21) + 0.5)
        nodes = np.array(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1).T
        kernels = []
        for matrix in A:
            displacement = nodes[:, None, :] - (nodes @ matrix.T)[None, :, :]
            kernels.append(np.exp(-np.sum(displacement ** 2, axis=2) / 0.1) * dx ** 2 / (0.1 * np.pi))
        initial = np.exp(-np.sum(nodes ** 2, axis=1) / 2) * dx ** 2 / (2 * np.pi)
        prior = SwitchPrior(0.4, 1, 3, 0.3)
        starts, times, weights = prior.histories()
        joint = initial[:, None] / initial.sum() * weights[None, :]
        grid = density_grid_filter(Y[:4], A, C, 3, prior=prior, config=config)
        for k in range(4):
            switched = (times > 0) & (times <= k + 1)
            modes = np.where(switched, 1 - starts, starts)
            predicted = np.column_stack([kernels[mode] @ joint[:, h] for h, mode in enumerate(modes)])
            likelihood = student_t.pdf(Y[k] - nodes @ C, 3, scale=np.sqrt(0.1 / 3))
            joint = predicted * likelihood[:, None]
            joint /= joint.sum()
            assert_allclose(grid.x_hat[k], joint.sum(axis=1) @ nodes, atol=1e-11)
            self.assertAlmostEqual(grid.p_b[k], joint[:, modes == 1].sum(), places=11)
            self.assertAlmostEqual(grid.p_switched[k], joint[:, switched].sum(), places=11)

    def test_convergence_checks_reject_underresolved_grid(self):
        with self.assertRaises(ConvergenceError):
            verified_density_filter(Y[:3], A, C, 3, prior=SwitchPrior(0, start_a=1),
                                    config=GridConfig(7, 5))
        diagnostic = verified_density_filter(Y[:3], A, C, 3, prior=SwitchPrior(0, start_a=1),
                                              config=GridConfig(7, 5), require_convergence=False)
        self.assertFalse(diagnostic.diagnostics["convergence_passed"])

    def test_grid_causality_and_no_second_switch(self):
        prior = SwitchPrior(1, 2, 2, 1)
        first = density_grid_filter(Y[:4], A, C, 3, prior=prior, config=GridConfig(25, 4))
        changed = Y[:4].copy()
        changed[-1] = 100
        second = density_grid_filter(changed, A, C, 3, prior=prior, config=GridConfig(25, 4))
        assert_allclose(first.x_hat[:3], second.x_hat[:3])
        assert_allclose(first.p_switched, [0, 1, 1, 1], atol=1e-12)
        assert_allclose(first.p_b, [0, 1, 1, 1], atol=1e-12)


class RunnerTests(unittest.TestCase):
    def fixture(self, directory, injection=False, finite=False):
        path = Path(directory) / ("inject_nu3.npz" if injection else "main_nuinf.npz")
        # Reading any of these forbidden arrays with allow_pickle=False fails.
        forbidden = np.array([{"must_not_be_read": True}], dtype=object)
        values = dict(y=np.tile(Y[:4], (2, 1)), A=np.tile(A, (2, 1, 1, 1)),
                      c=np.tile(C, (2, 1)), nu=np.full(2, 3 if finite else np.inf),
                      q=0.05, r=0.1, T=4, seed=5, version="fixture",
                      x=forbidden, tau=forbidden, lam=forbidden,
                      s=np.array([[0, 1, 1, 1], [1, 0, 0, 0]], dtype=np.int8))
        if injection:
            values.update(t_o=3, a_grid=np.array([0., 1., 2., 3., 5., 10., 20.]))
        np.savez(path, **values)
        return path

    def test_public_input_boundary_and_known_start_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fixture(directory)
            public, metadata = read_inputs(path)
            self.assertEqual(set(public), {"y", "A", "c", "nu", "q", "r"})
            self.assertEqual(len(public["y"]), 2)
            known, selected = read_inputs(path, "known-a")
            assert_allclose(selected["source_sequence_indices"], [0])
            self.assertEqual(len(known["y"]), 1)
            result = predict_public_batch(public, metadata, SwitchPrior(0.5, 2, 3))
            self.assertEqual(result["x_hat"].shape, (2, 4, 2))
            self.assertFalse(bool(result["score_computed"]))
            self.assertFalse(any("mse" in key or "loss" in key for key in result))
            self.assertTrue(result["analytic_exact"].all())
            json.loads(str(result["diagnostics_json"]))

    def test_injection_axes_alignment_and_no_future_injection_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fixture(directory, injection=True)
            public, metadata = read_inputs(path)
            observations = public["y"].copy()
            prior = SwitchPrior(0.5, 2, 3)
            result = predict_public_batch(public, metadata, prior)
            self.assertEqual(result["x_hat"].shape, (7, 2, 4, 2))
            self.assertEqual(result["P"].shape, (7, 2, 4, 2, 2))
            for j in range(2):
                direct = gaussian_history_filter(public["y"][j], A, C, prior=prior)
                assert_allclose(result["x_hat"][0, j], direct.x_hat)
                injected = public["y"][j].copy()
                injected[2] += 20 * np.sqrt(0.1)
                direct_injected = gaussian_history_filter(injected, A, C, prior=prior)
                assert_allclose(result["x_hat"][-1, j], direct_injected.x_hat)
                assert_allclose(result["x_hat"][-1, j, :2], direct.x_hat[:2])
            assert_allclose(public["y"], observations)

    def test_student_output_is_not_mislabeled_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fixture(directory, finite=True)
            public, metadata = read_inputs(path, limit=1, steps=2)
            result = predict_public_batch(public, metadata, SwitchPrior(0, start_a=1),
                                          config=GridConfig(17, 4), check_grid=False)
            self.assertFalse(result["analytic_exact"].any())
            self.assertFalse(result["convergence_checked"].any())
            self.assertTrue(bool(result["partial_run"]))
            destination = Path(directory) / "predictions.npz"
            np.savez_compressed(destination, **result)
            with np.load(destination, allow_pickle=False) as saved:
                for key in saved.files:
                    saved[key]  # All output metadata must be pickle-free.

    def test_suite_contains_all_nine_files(self):
        paths = benchmark_paths(Path("data"), "all")
        self.assertEqual(len(paths), 9)
        self.assertEqual(len(set(paths)), 9)


@unittest.skipUnless(importlib.util.find_spec('finufft'), 'optional fast dependency')
class FastTransitionTests(unittest.TestCase):
    def test_fast_transition_matches_direct_gaussian_sum(self):
        from src.bayes_filters import _grid, _transition_matrices
        rng = np.random.default_rng(34)
        config = GridConfig(23, 4, transition_backend='finufft')
        nodes, dx = _grid(config)
        mass = rng.random((len(nodes), 2))
        mass /= mass.sum()
        kernels = _transition_matrices(nodes, dx, A, 0.05, config)
        for matrix, kernel in zip(A, kernels):
            distance = nodes[:, None] - (nodes @ matrix.T)[None, :]
            direct = dx**2 / (2*np.pi*0.05) * np.exp(-np.sum(distance**2, axis=-1)/(2*0.05))
            assert_allclose(kernel @ mass, direct @ mass, atol=1e-12, rtol=1e-9)

    def test_fast_full_filter_matches_sparse_quadrature(self):
        for nu in [3., 5., 10., np.inf]:
            kwargs = dict(y=Y, A=A, c=C, nu=nu, prior=SwitchPrior(.5, 2, 4))
            direct = density_grid_filter(**kwargs, config=GridConfig(41, 5))
            fast = density_grid_filter(**kwargs, config=GridConfig(41, 5, transition_backend='finufft'))
            for name in ['x_hat', 'x_pred', 'P', 'p_b', 'p_switched', 'log_predictive']:
                assert_allclose(getattr(fast, name), getattr(direct, name), atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()

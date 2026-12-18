"""Bayesian reference filters for the single-switch model.

Gaussian: exact finite mixture of Kalman filters, up to floating-point error.
Student-t: exact density recursion evaluated by deterministic state-space
quadrature. A finite grid is NOT an exact/theoretically optimal estimator.

Public filter APIs take observations and known parameters only. They never
receive the true state, true regime path, switch time, or latent precisions.
See docs/bayesian_formulations.md for equations and numerical qualifications.
"""

from dataclasses import dataclass, field, replace
import math
from numbers import Integral
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.spatial import cKDTree
from scipy.special import betaln, logsumexp


@dataclass(frozen=True)
class SwitchPrior:
    probability: float = 0.5
    first: int = 15
    last: int = 45
    start_a: float = 0.5

    def __post_init__(self):
        if not 0 <= self.probability <= 1 or not 0 <= self.start_a <= 1:
            raise ValueError("probability and start_a must lie in [0, 1]")
        if (isinstance(self.first, bool) or isinstance(self.last, bool)
                or not isinstance(self.first, Integral) or not isinstance(self.last, Integral)
                or not 1 <= self.first <= self.last):
            raise ValueError("switch window must have integer endpoints 1 <= first <= last")

    def hazard(self, t):
        """P(tau=t | tau>=t); tau=t first affects x_t and y_t."""
        if t < self.first or t > self.last:
            return 0.0
        mass = self.probability / (self.last - self.first + 1)
        return mass / (1.0 - mass * (t - self.first))

    def histories(self):
        """Only positive-prior histories; tau=-1 denotes no switch."""
        starts, times, weights = [], [], []
        for start, prob_start in [(0, self.start_a), (1, 1 - self.start_a)]:
            candidates = [(-1, 1 - self.probability)]
            mass = self.probability / (self.last - self.first + 1)
            candidates += [(t, mass) for t in range(self.first, self.last + 1)]
            for t, prob_time in candidates:
                weight = prob_start * prob_time
                if weight > 0:
                    starts.append(start)
                    times.append(t)
                    weights.append(weight)
        return np.array(starts), np.array(times), np.array(weights)


@dataclass
class FilterResult:
    x_hat: np.ndarray
    x_pred: np.ndarray
    P: np.ndarray
    p_b: np.ndarray
    p_switched: np.ndarray
    log_predictive: np.ndarray
    diagnostics: dict = field(default_factory=dict)


def _result(T):
    return FilterResult(np.empty((T, 2)), np.empty((T, 2)),
                        np.empty((T, 2, 2)), np.empty(T), np.empty(T), np.empty(T))


def _validate(y, A, c, q, r, m0, P0):
    y, A, c = (np.asarray(v, dtype=float) for v in (y, A, c))
    m0 = np.zeros(2) if m0 is None else np.asarray(m0, dtype=float)
    P0 = np.eye(2) if P0 is None else np.asarray(P0, dtype=float)
    if y.ndim != 1 or not y.size or A.shape != (2, 2, 2) or c.shape != (2,):
        raise ValueError("expected y:(T,), A:(2,2,2), c:(2,)")
    if m0.shape != (2,) or P0.shape != (2, 2):
        raise ValueError("expected m0:(2,), P0:(2,2)")
    if not all(np.isfinite(v).all() for v in (y, A, c, m0, P0)):
        raise ValueError("observations and model parameters must be finite")
    if not np.isfinite(q) or not np.isfinite(r) or q <= 0 or r <= 0:
        raise ValueError("q and r must be finite and positive")
    if not np.allclose(P0, P0.T) or np.linalg.eigvalsh(P0).min() <= 0:
        raise ValueError("P0 must be symmetric positive definite")
    return y, A, c, m0, P0


def measurement_logpdf(residual, nu, r):
    """Normal or variance-normalized Student-t log density; r is VARIANCE."""
    if not np.isfinite(r) or r <= 0 or not (nu > 2):
        raise ValueError("require r > 0 and nu > 2 (or positive infinity)")
    e = np.asarray(residual, dtype=float)
    if np.isposinf(nu):
        return -0.5 * (np.log(2 * np.pi * r) + e ** 2 / r)
    r_nu = r * (1 - 2 / nu)
    # log(1 + e^2/(nu*r_nu)), without squaring potentially huge outliers.
    with np.errstate(divide="ignore"):
        log_ratio = 2 * np.log(np.abs(e)) - np.log(nu) - np.log(r_nu)
    return (-0.5 * (np.log(nu) + np.log(r_nu)) - betaln(nu / 2, 0.5)
            - 0.5 * (nu + 1) * np.logaddexp(0.0, log_ratio))


def gaussian_history_filter(y, A, c, q=0.05, r=0.1, prior=None,
                            m0=None, P0=None, keep_history_weights=False):
    """Exact Gaussian filter: 64 histories by default, 32 for a known start.

    q is the process variance per coordinate (Q=qI). History weights contain
    the switch prior already; do NOT additionally multiply by the hazard.
    """
    prior = SwitchPrior() if prior is None else prior
    y, A, c, m0, P0 = _validate(y, A, c, q, r, m0, P0)
    starts, times, weights = prior.histories()
    H, T = len(weights), len(y)
    m = np.repeat(m0[None], H, axis=0)
    P = np.repeat(P0[None], H, axis=0)
    log_weights = np.log(weights)
    result = _result(T)
    history_weights = np.empty((T, H)) if keep_history_weights else None
    eye = np.eye(2)
    for k, observation in enumerate(y):
        switched = (times > 0) & (times <= k + 1)
        modes = np.where(switched, 1 - starts, starts)
        matrices = A[modes]
        m = np.einsum("hij,hj->hi", matrices, m)
        P = matrices @ P @ matrices.transpose(0, 2, 1) + q * eye
        result.x_pred[k] = np.exp(log_weights) @ m
        Pc = P @ c
        S = Pc @ c + r
        innovation = observation - m @ c
        log_likelihood = -0.5 * (np.log(2 * np.pi * S) + innovation ** 2 / S)
        unnormalized = log_weights + log_likelihood
        normalizer = logsumexp(unnormalized)
        if not np.isfinite(normalizer):
            raise FloatingPointError("nonfinite Gaussian evidence")
        log_weights = unnormalized - normalizer
        weights = np.exp(log_weights)
        K = Pc / S[:, None]
        m = m + K * innovation[:, None]
        B = eye - K[:, :, None] * c[None, None, :]
        P = B @ P @ B.transpose(0, 2, 1) + r * K[:, :, None] * K[:, None, :]
        mean = weights @ m
        centered = m - mean
        covariance = np.einsum("h,hij->ij", weights, P)
        covariance += np.einsum("h,hi,hj->ij", weights, centered, centered)
        result.x_hat[k] = mean
        result.P[k] = (covariance + covariance.T) / 2
        result.p_b[k] = weights[modes == 1].sum()
        result.p_switched[k] = weights[switched].sum()
        result.log_predictive[k] = normalizer
        if history_weights is not None:
            history_weights[k] = weights
    result.diagnostics = {"backend": "gaussian_history_bank", "analytic_exact": True,
                          "history_count": H, "convergence_checked": False}
    if history_weights is not None:
        result.diagnostics.update(history_weights=history_weights,
                                  history_starts=starts, history_times=times)
    return result


@dataclass(frozen=True)
class GridConfig:
    points: int = 61
    half_width: float = 5.0
    transition_tail: float = 1e-12
    max_kernel_mib: float = 1024.0
    transition_backend: str = "sparse"

    def __post_init__(self):
        if isinstance(self.points, bool) or not isinstance(self.points, Integral) or self.points < 5:
            raise ValueError("grid points must be an integer >= 5")
        if not np.isfinite(self.half_width) or self.half_width <= 0:
            raise ValueError("half_width must be finite and positive")
        if not 0 < self.transition_tail < 1:
            raise ValueError("transition_tail must lie in (0,1)")
        if not np.isfinite(self.max_kernel_mib) or self.max_kernel_mib <= 0:
            raise ValueError("max_kernel_mib must be finite and positive")
        if self.transition_backend not in {"sparse", "finufft"}:
            raise ValueError("transition_backend must be sparse or finufft")


def _grid(config):
    dx = 2 * config.half_width / config.points
    axis = -config.half_width + dx * (np.arange(config.points) + 0.5)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()]), dx


def _transition_matrices(nodes, dx, A, q, config):
    """K[j,i] = cell_area * N(node_j; A @ node_i, q I).

    No column normalization: boundary/truncation errors remain measurable.
    Gaussian transitions beyond the indicated radial tail are omitted. For
    an isotropic 2-D Gaussian that continuous radial tail is exactly exp(-R²/2q).
    """
    if config.transition_backend == "finufft":
        return [_FourierGaussianKernel(nodes, dx, matrix, q) for matrix in A]
    radius = math.sqrt(-2 * q * math.log(config.transition_tail))
    count = len(nodes)
    neighbors = min(count, (2 * math.ceil(radius / dx) + 3) ** 2)
    estimated_mib = count * neighbors * 48 / 2 ** 20
    if estimated_mib > config.max_kernel_mib:
        raise MemoryError(f"estimated kernel construction working set {estimated_mib:.0f} MiB "
                          f"exceeds {config.max_kernel_mib:g} MiB; increase the explicit limit")
    tree = cKDTree(nodes)
    kernels = []
    for matrix in A:
        means = nodes @ matrix.T
        distances = tree.sparse_distance_matrix(cKDTree(means), radius,
                                               output_type="coo_matrix")
        distances.data = np.exp(-distances.data ** 2 / (2 * q)) * dx ** 2 / (2 * np.pi * q)
        kernels.append(distances.tocsr())
    return kernels


class _FourierGaussianKernel:
    """Evaluate the midpoint Gaussian sum using one NUFFT and a regular FFT.

    The two real incoming densities are packed into one complex transform.
    Fourier coefficients are folded onto the target grid exactly, including
    their midpoint phase; this does not interpolate or collapse densities.
    """

    def __init__(self, nodes, dx, matrix, q):
        import finufft
        from scipy.fft import next_fast_len

        means = nodes @ matrix.T
        radius = math.sqrt(-2 * q * math.log(1e-15))
        self.points = int(round(math.sqrt(len(nodes))))
        # The period aligns with the target spacing and separates all images
        # from the target/source displacement box by at least radius.
        self.fft_points = next_fast_len(math.ceil(
            (np.max(np.abs(nodes)) + np.max(np.abs(means)) + radius) / dx))
        period = self.fft_points * dx
        cutoff = math.ceil(period * math.sqrt(-2 * math.log(1e-15) / q) / (2 * math.pi))
        indices = np.arange(-cutoff, cutoff + 1)
        omega = 2 * math.pi / period * indices
        self.multiplier = (dx / period) ** 2 * np.exp(
            -0.5 * q * (omega[:, None] ** 2 + omega[None, :] ** 2)
            + 1j * nodes[0, 0] * (omega[:, None] + omega[None, :]))
        self.fold_indices = (indices[:, None] % self.fft_points * self.fft_points
                             + indices[None, :] % self.fft_points).ravel()
        self.source = finufft.Plan(1, (len(indices), len(indices)), isign=-1,
                                  eps=1e-12, nthreads=1)
        scaled = means * (2 * np.pi / period)
        self.source.setpts(np.ascontiguousarray(scaled[:, 0]),
                           np.ascontiguousarray(scaled[:, 1]))

    def __matmul__(self, mass):
        from scipy.fft import ifft2

        coefficients = self.source.execute(mass[:, 0] + 1j * mass[:, 1]) * self.multiplier
        size = self.fft_points ** 2
        real = np.bincount(self.fold_indices, weights=coefficients.real.ravel(), minlength=size)
        imag = np.bincount(self.fold_indices, weights=coefficients.imag.ravel(), minlength=size)
        transformed = ifft2((real + 1j * imag).reshape(self.fft_points, self.fft_points)) * size
        selected = transformed[:self.points, :self.points]
        values = np.column_stack([selected.real.ravel(), selected.imag.ravel()])
        if values.min() < -1e-11 * max(1.0, mass.sum()):
            raise FloatingPointError("negative mass beyond NUFFT roundoff tolerance")
        return np.maximum(values, 0.0)


def density_grid_filter(y, A, c, nu, q=0.05, r=0.1, prior=None,
                        config=None, m0=None, P0=None):
    """Exact four-density recursion, approximated by midpoint quadrature.

    Discrete states are (start a, unswitched), (start b, unswitched),
    (start a, switched), (start b, switched). Their current modes are a,b,b,a.
    We sum whole densities, never replace a mixture by a Gaussian.
    Returns approximation diagnostics; use verified_density_filter to compare
    resolution and integration domain before accepting benchmark predictions.
    """
    prior = SwitchPrior() if prior is None else prior
    config = GridConfig() if config is None else config
    y, A, c, m0, P0 = _validate(y, A, c, q, r, m0, P0)
    measurement_logpdf(0.0, nu, r)  # validate the sensor distribution
    nodes, dx = _grid(config)
    kernels = _transition_matrices(nodes, dx, A, q, config)
    centered = nodes - m0
    exponent = np.einsum("ni,ij,nj->n", centered, np.linalg.inv(P0), centered)
    initial = np.exp(-exponent / 2) * dx ** 2 / (2 * np.pi * np.sqrt(np.linalg.det(P0)))
    initial_mass = initial.sum()
    if not initial_mass > 0:
        raise FloatingPointError("initial state lies outside the numerical grid")
    mass = np.zeros((len(nodes), 4))
    mass[:, 0] = initial * prior.start_a / initial_mass
    mass[:, 1] = initial * (1 - prior.start_a) / initial_mass
    boundary = np.max(np.abs(nodes), axis=1) >= config.half_width - 2 * dx
    max_boundary = float(mass[boundary].sum())
    max_mass_error = abs(initial_mass - 1.0)
    result = _result(len(y))
    for k, observation in enumerate(y):
        hazard = prior.hazard(k + 1)
        incoming = mass.copy()
        incoming[:, 0:2] *= 1 - hazard
        incoming[:, 2] += hazard * mass[:, 0]
        incoming[:, 3] += hazard * mass[:, 1]
        predicted = np.empty_like(mass)
        predicted[:, [0, 3]] = kernels[0] @ incoming[:, [0, 3]]
        predicted[:, [1, 2]] = kernels[1] @ incoming[:, [1, 2]]
        total = predicted.sum()
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("predicted mass vanished; enlarge/refine the grid")
        max_mass_error = max(max_mass_error, abs(total - 1))
        # Global normalization does not alter the posterior after the likelihood
        # update. Record the defect before normalizing, rather than concealing it.
        predicted /= total
        result.x_pred[k] = predicted.sum(axis=1) @ nodes
        max_boundary = max(max_boundary, float(predicted[boundary].sum()))
        log_likelihood = measurement_logpdf(observation - nodes @ c, nu, r)
        with np.errstate(divide="ignore"):
            log_joint = np.log(predicted) + log_likelihood[:, None]
        normalizer = logsumexp(log_joint)
        if not np.isfinite(normalizer):
            raise FloatingPointError("nonfinite grid evidence")
        mass = np.exp(log_joint - normalizer)
        marginal = mass.sum(axis=1)
        mean = marginal @ nodes
        centered = nodes - mean
        result.x_hat[k] = mean
        result.P[k] = np.einsum("n,ni,nj->ij", marginal, centered, centered)
        result.p_b[k] = mass[:, [1, 2]].sum()
        result.p_switched[k] = mass[:, 2:4].sum()
        result.log_predictive[k] = normalizer
        max_boundary = max(max_boundary, float(mass[boundary].sum()))
    result.diagnostics = {
        "backend": "density_midpoint_quadrature", "analytic_exact": False,
        "convergence_checked": False, "grid_points": config.points,
        "grid_half_width": config.half_width, "grid_spacing": dx,
        "transition_tail": config.transition_tail,
        "transition_backend": config.transition_backend,
        "max_mass_defect": float(max_mass_error),
        "max_boundary_mass": float(max_boundary),
    }
    return result


def _compare_results(left, right, atol, rtol):
    fields = ("x_hat", "x_pred", "P", "p_b", "p_switched")
    report = {}
    for name in fields:
        x, y = getattr(left, name), getattr(right, name)
        difference = np.abs(x - y)
        report[name] = {"max_abs": float(difference.max()),
                        "scaled_error": float(np.max(difference / (atol + rtol * np.abs(y))))}
    return report


class ConvergenceError(RuntimeError):
    pass


def verified_density_filter(y, A, c, nu, q=0.05, r=0.1, prior=None,
                            config=None, atol=1e-3, rtol=1e-3,
                            mass_tolerance=1e-5, boundary_tolerance=1e-5,
                            require_convergence=True, m0=None, P0=None):
    """Check grid refinement AND domain expansion, without using true states.

    Passing these checks is empirical numerical agreement, not a rigorous
    global error certificate or a claim of exactness. Return the widest/final
    grid. Failed checks raise by default, before any benchmark output is saved.
    """
    if not all(np.isfinite(v) and v > 0 for v in
               [atol, rtol, mass_tolerance, boundary_tolerance]):
        raise ValueError("convergence tolerances must be finite and positive")
    base = GridConfig() if config is None else config
    fine = replace(base, points=math.ceil(1.5 * base.points))
    # Enlarge the domain and maintain or improve the fine-grid spacing.
    wide = replace(fine, half_width=1.2 * fine.half_width,
                   points=math.ceil(1.2 * fine.points))
    common = dict(y=y, A=A, c=c, nu=nu, q=q, r=r, prior=prior, m0=m0, P0=P0)
    coarse_result = density_grid_filter(**common, config=base)
    fine_result = density_grid_filter(**common, config=fine)
    wide_result = density_grid_filter(**common, config=wide)
    refinement = _compare_results(coarse_result, fine_result, atol, rtol)
    expansion = _compare_results(fine_result, wide_result, atol, rtol)
    agreement = all(v["scaled_error"] <= 1 for report in [refinement, expansion]
                    for v in report.values())
    # Diagnostics on the two final domains; a coarse-grid defect is addressed
    # by refinement, but the candidate output and comparison must be resolved.
    diagnostics_ok = all(
        result.diagnostics["max_mass_defect"] <= mass_tolerance
        and result.diagnostics["max_boundary_mass"] <= boundary_tolerance
        for result in [fine_result, wide_result])
    passed = bool(agreement and diagnostics_ok)
    wide_result.diagnostics.update(
        convergence_checked=True, convergence_passed=passed,
        refinement=refinement, domain_expansion=expansion,
        comparison_diagnostics=fine_result.diagnostics,
        atol=atol, rtol=rtol, mass_tolerance=mass_tolerance,
        boundary_tolerance=boundary_tolerance)
    if require_convergence and not passed:
        largest = max(v["scaled_error"] for report in [refinement, expansion]
                      for v in report.values())
        raise ConvergenceError(
            f"grid check failed: largest scaled difference={largest:.3g}; "
            f"mass defect={wide_result.diagnostics['max_mass_defect']:.3g}, "
            f"boundary mass={wide_result.diagnostics['max_boundary_mass']:.3g}. "
            "Increase grid points and/or domain before treating this as a reference.")
    return wide_result


def student_update_gaussian_prior(m, P, y, c, nu, r=0.1, tolerance=1e-10):
    """One exact Bayesian update for a Gaussian prior, via 1-D quadrature.

    This is NOT a closed exact recursive Student-t filter: the posterior is
    non-Gaussian. Reusing only its returned moments would be an approximation.
    Quadrature integrates the scalar projection z=c.T@x and uses Gaussian
    conditioning to recover both state moments. No latent true lambda is used.
    """
    _, _, c, m, P = _validate([y], np.repeat(np.eye(2)[None], 2, axis=0),
                              c, 1.0, r, m, P)
    measurement_logpdf(0.0, nu, r)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive")
    Pc = P @ c
    S0 = float(c @ Pc)
    e = float(y - c @ m)
    if S0 == 0:
        return m.copy(), P.copy(), {"quadrature_error": 0.0}
    if np.isposinf(nu):
        return (m + Pc * e / (S0 + r), P - np.outer(Pc, Pc) / (S0 + r),
                {"quadrature_error": 0.0})
    root = math.sqrt(S0)
    reference = float(measurement_logpdf(e, nu, r))

    def integrand(u, power):
        log_density = (-0.5 * (u * u + math.log(2 * math.pi))
                       + float(measurement_logpdf(e - root * u, nu, r)) - reference)
        return (u ** power) * math.exp(log_density)

    integrals, errors = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        for power in range(3):
            value, error = quad(integrand, -np.inf, np.inf, args=(power,),
                                epsabs=tolerance, epsrel=tolerance, limit=250)
            integrals.append(value)
            errors.append(error)
    z0, z1, z2 = integrals
    if not np.isfinite(z0) or z0 <= 0:
        raise FloatingPointError("quadrature evidence vanished")
    Eu = z1 / z0
    variance_u = z2 / z0 - Eu ** 2
    mean = m + Pc / root * Eu
    covariance = P + np.outer(Pc, Pc) / S0 * (variance_u - 1)
    return mean, covariance, {"quadrature_error": max(errors),
                              "log_evidence": math.log(z0) + reference}

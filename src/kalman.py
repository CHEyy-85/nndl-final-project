"""The one Kalman predict/update routine every filter is built on.

All functions broadcast over leading axes, so one call runs many filters at
once (sequences x particles x modes). Shapes: m (..., 2), P (..., 2, 2),
A (..., 2, 2), c (..., 2), y and R (...). R is the measurement noise VARIANCE
for that step (a Student-t filter passes r_nu / lambda, never r).
"""

import numpy as np

from src.generator import TAU_MIN, TAU_MAX

_LOG_2PI = np.log(2.0 * np.pi)


def kf_predict(m, P, A, q):
    """m <- A m,  P <- A P A^T + q I."""
    m = np.einsum("...ab,...b->...a", A, m)
    P = A @ P @ np.swapaxes(A, -1, -2) + q * np.eye(2)
    return m, P


def kf_update(m, P, y, c, R):
    """Measurement update for the scalar y = c^T x + v, v ~ N(0, R).

    Returns (m, P, loglik), where loglik = log N(y; c^T m_pred, c^T P_pred c + R),
    the predictive log-likelihood every bank / IMM / particle weight uses.
    """
    Pc = np.einsum("...ab,...b->...a", P, c)
    S = np.einsum("...a,...a->...", c, Pc) + R
    e = y - np.einsum("...a,...a->...", c, m)
    K = Pc / S[..., None]
    m = m + K * e[..., None]
    P = P - K[..., :, None] * Pc[..., None, :]
    loglik = -0.5 * (_LOG_2PI + np.log(S) + e**2 / S)
    return m, P, loglik


def vb_update(m_pred, P_pred, y, c, nu, r, iters=10):
    """Variational Student-t measurement update (outline Algorithm 'Variational Student-t update').

    Mean-field q(x) q(lambda): alternate a Kalman update with R = r_nu / E[lambda]
    and E[lambda] = (nu + 1) / (nu + ((y - c^T m)^2 + c^T P c) / r_nu).
    r is the noise VARIANCE; r_nu = r (nu - 2) / nu is computed here. nu broadcasts
    over the leading axes and may be np.inf (then this is exactly kf_update, E[lambda] = 1).
    Returns (m, P, E_lambda).
    """
    nu = np.asarray(nu, dtype=float)
    finite = np.isfinite(nu)
    nu_f = np.where(finite, nu, 3.0)                          # placeholder where nu = inf
    r_nu = np.where(finite, r * (nu_f - 2.0) / nu_f, r)
    E_lam = np.ones(np.broadcast_shapes(np.shape(y), nu.shape))
    for _ in range(iters):
        m, P, _ = kf_update(m_pred, P_pred, y, c, r_nu / E_lam)
        delta = (y - np.einsum("...a,...a->...", c, m)) ** 2 + np.einsum(
            "...a,...ab,...b->...", c, P, c)
        E_lam = np.where(finite, (nu_f + 1.0) / (nu_f + delta / r_nu), 1.0)
    return m, P, E_lam


def switch_hazard(t):
    """h_t = P(switch at t | no switch before t) under the data prior (README Section 2).

    t is 1-based (scalar or array). Given the start mode, P(no switch) = 1/2 and
    P(switch at tau) = 1/62 for each tau in 15..45; h_t is 0 outside that window.
    """
    t = np.asarray(t, dtype=float)
    n2 = 2.0 * (TAU_MAX - TAU_MIN + 1)                    # 62
    inside = (t >= TAU_MIN) & (t <= TAU_MAX)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (1.0 / n2) / (1.0 - (t - TAU_MIN) / n2)
    return np.where(inside, h, 0.0)

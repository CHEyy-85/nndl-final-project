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

"""Baseline filters that output in the README Section 5 format (x_hat, p_b).

bank64 : exact Bayes over the 64 mode histories, Gaussian noise of variance r.
         Exact at nu = inf; used to validate the particle filter.
rbpf   : Rao-Blackwellized particle filter (mixture Kalman filter). Each particle
         samples lambda_t from its prior and the mode s_t from its optimal
         proposal p(s_t | s_{t-1}, has_switched, lambda_t, y_{1:t}); x is handled
         exactly by a Kalman filter. Converges to the Bayes optimum as N grows.

Inputs follow the data contract: y (J, T), A (J, 2, 2, 2) with A[:, 0] = A_a,
c (J, 2), u = 1/nu (J,) (0 = Gaussian). Mode index 0 = a, 1 = b.
"""

import numpy as np

from src.generator import Q, R, TAU_MIN, TAU_MAX
from src.kalman import kf_predict, kf_update, switch_hazard


# ---------------------------------------------------------------------------
# 64-history bank
# ---------------------------------------------------------------------------

def mode_histories(T):
    """The 64 mode paths allowed by the prior, (64, T) int, and their log prior (64,)."""
    taus = np.arange(TAU_MIN, TAU_MAX + 1)
    paths, logp = [], []
    for s0 in (0, 1):
        paths.append(np.full(T, s0))
        logp.append(np.log(0.25))                             # start s0, no switch
        for tau in taus:
            p = np.full(T, s0)
            p[tau - 1:] = 1 - s0                               # s_tau is the new mode
            paths.append(p)
            logp.append(np.log(0.25 / len(taus)))              # 1/124
    return np.array(paths), np.array(logp)


def bank64(y, A, c, q=Q, r=R):
    """One Kalman filter per mode history, weighted by exact Bayes.

    Assumes Gaussian noise of variance r, so it is exact only at nu = inf.
    Returns {"x_hat": (J, T, 2), "p_b": (J, T)}.
    """
    J, T = y.shape
    paths, logprior = mode_histories(T)                       # (H, T), (H,)
    H = len(paths)
    A_paths = A[:, paths]                                     # (J, H, T, 2, 2)
    m = np.zeros((J, H, 2))
    P = np.broadcast_to(np.eye(2), (J, H, 2, 2)).copy()
    logpost = np.broadcast_to(logprior, (J, H)).copy()
    x_hat, p_b = np.zeros((J, T, 2)), np.zeros((J, T))
    for k in range(T):
        m, P = kf_predict(m, P, A_paths[:, :, k], q)
        m, P, ll = kf_update(m, P, y[:, k, None], c[:, None], r)
        logpost += ll
        w = np.exp(logpost - logpost.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        x_hat[:, k] = np.einsum("jh,jha->ja", w, m)
        p_b[:, k] = w @ paths[:, k]
    return {"x_hat": x_hat, "p_b": p_b}


# ---------------------------------------------------------------------------
# Rao-Blackwellized particle filter
# ---------------------------------------------------------------------------

def _systematic_resample(w, rng):
    """Systematic resampling, one row per sequence: w (R, N) -> indices (R, N)."""
    Rr, N = w.shape
    cw = np.cumsum(w, 1)
    cw[:, -1] = 1.0
    u = (rng.random((Rr, 1)) + np.arange(N)) / N              # (R, N), in [0, 1)
    off = np.arange(Rr)[:, None]                              # shift rows apart, then
    pos = np.searchsorted((cw + off).ravel(), (u + off).ravel(), side="right")
    return np.minimum(pos.reshape(Rr, N) - off * N, N - 1)    # one sorted search


def _rbpf_chunk(y, A, c, u, N, rng, q, r):
    J, T = y.shape
    gauss = u == 0
    r_nu = r * (1.0 - 2.0 * u)                                # (J,)
    shape = np.where(gauss, 1.0, 0.5 / np.where(gauss, 1.0, u))   # nu / 2
    scale = 2.0 * u                                           # numpy gamma takes a scale

    s = rng.integers(0, 2, (J, N))                            # start mode, uniform
    switched = np.zeros((J, N), bool)
    m = np.zeros((J, N, 2))
    P = np.broadcast_to(np.eye(2), (J, N, 2, 2)).copy()
    logw = np.zeros((J, N))
    modes = np.arange(2)
    A_b = A[:, None]                                          # (J, 1, 2, 2, 2): both modes
    x_hat, p_b = np.zeros((J, T, 2)), np.zeros((J, T))

    for k in range(T):
        lam = rng.gamma(shape[:, None], np.where(gauss, 1.0, scale)[:, None], (J, N))
        lam[gauss] = 1.0
        Rk = r_nu[:, None] / lam                              # (J, N)

        # Predict and update under BOTH modes; s_t produces x_t, so this comes first.
        mp, Pp = kf_predict(m[:, :, None], P[:, :, None], A_b, q)          # (J,N,2,2), (J,N,2,2,2)
        mu, Pu, logL = kf_update(mp, Pp, y[:, k, None, None], c[:, None, None], Rk[..., None])

        # Prior over the next mode: stay w.p. 1 - h, flip w.p. h, unless already switched.
        h = np.where(switched, 0.0, switch_hazard(k + 1))     # (J, N)
        prior = np.where(modes == s[..., None], (1.0 - h)[..., None], h[..., None])

        # Optimal mode proposal: draw s_t prop. to prior * likelihood; weight by the sum.
        with np.errstate(divide="ignore"):
            lp = np.log(prior) + logL                         # (J, N, 2)
        mx = lp.max(-1, keepdims=True)
        pr = np.exp(lp - mx)
        tot = pr.sum(-1)
        logw += mx[..., 0] + np.log(tot)
        s_new = (rng.random((J, N)) < pr[..., 1] / tot).astype(np.int64)
        switched |= s_new != s
        s = s_new

        sel = s[..., None, None]
        m = np.take_along_axis(mu, sel, 2)[:, :, 0]
        P = np.take_along_axis(Pu, sel[..., None], 2)[:, :, 0]

        logw -= logw.max(1, keepdims=True)
        w = np.exp(logw)
        w /= w.sum(1, keepdims=True)
        x_hat[:, k] = np.einsum("jn,jna->ja", w, m)          # estimate before resampling
        p_b[:, k] = (w * s).sum(1)

        rows = np.nonzero(1.0 / (w**2).sum(1) < N / 2)[0]   # ESS < N/2
        if len(rows):
            idx = _systematic_resample(w[rows], rng)
            ar = rows[:, None]
            s[rows], switched[rows] = s[ar, idx], switched[ar, idx]
            m[rows], P[rows] = m[ar, idx], P[ar, idx]
            logw[rows] = 0.0
    return x_hat, p_b


def rbpf(y, A, c, u, N=1000, seed=0, q=Q, r=R, chunk=100):
    """Rao-Blackwellized particle filter with the optimal mode proposal.

    u     : (J,) tail parameter 1/nu, 0 = Gaussian (the 'u' key of a batch).
    N     : particles per sequence.
    seed  : int or np.random.Generator. Results depend on (seed, chunk).
    chunk : sequences processed at once (memory ~ chunk * N * 600 bytes).
    Returns {"x_hat": (J, T, 2), "p_b": (J, T)}.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    y, A, c = np.asarray(y, float), np.asarray(A, float), np.asarray(c, float)
    u = np.broadcast_to(np.asarray(u, float), (len(y),))
    J, T = y.shape
    x_hat, p_b = np.zeros((J, T, 2)), np.zeros((J, T))
    for i in range(0, J, chunk):
        sl = slice(i, i + chunk)
        x_hat[sl], p_b[sl] = _rbpf_chunk(y[sl], A[sl], c[sl], u[sl], N, rng, q, r)
    return {"x_hat": x_hat, "p_b": p_b}

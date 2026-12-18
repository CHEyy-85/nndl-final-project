"""Baseline filters that output in the README Section 5 format (x_hat, p_b).

kf_clair : clairvoyant Kalman filter, told the true mode path; Gaussian noise of
         variance r (the best linear filter given the modes at every nu).
bank64 : exact Bayes over the 64 mode histories, Gaussian noise of variance r.
         Exact at nu = inf; used to validate the particle filter.
imm    : interacting multiple model, Markov switching with probability p; robust=True
         swaps each mode's Kalman update for vb_update and its likelihood for Student-t.
rbpf   : Rao-Blackwellized particle filter (mixture Kalman filter). Each particle
         samples lambda_t from its prior and the mode s_t from its optimal
         proposal p(s_t | s_{t-1}, has_switched, lambda_t, y_{1:t}); x is handled
         exactly by a Kalman filter. Converges to the Bayes optimum as N grows.

Inputs follow the data contract: y (J, T), A (J, 2, 2, 2) with A[:, 0] = A_a,
c (J, 2), u = 1/nu (J,) (0 = Gaussian). Mode index 0 = a, 1 = b.
"""

import numpy as np
from scipy.special import gammaln

from src.generator import Q, R, TAU_MIN, TAU_MAX
from src.kalman import kf_predict, kf_update, switch_hazard, vb_update


# ---------------------------------------------------------------------------
# Clairvoyant Kalman filter
# ---------------------------------------------------------------------------

def kf_clair(y, A, c, s, q=Q, r=R):
    """Kalman filter told the true mode path s (J, T); noise treated as Gaussian, variance r.

    Not a lower bound when nu < inf: it is linear and uses R = r, so a filter that
    models the Student-t noise can beat it. Returns {"x_hat": (J, T, 2)}.
    """
    J, T = y.shape
    A_path = A[np.arange(J)[:, None], s]                      # (J, T, 2, 2)
    m, P = np.zeros((J, 2)), np.broadcast_to(np.eye(2), (J, 2, 2)).copy()
    x_hat = np.zeros((J, T, 2))
    for k in range(T):
        m, P = kf_predict(m, P, A_path[:, k], q)
        m, P, _ = kf_update(m, P, y[:, k], c, r)
        x_hat[:, k] = m
    return {"x_hat": x_hat}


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
# IMM and robust IMM
# ---------------------------------------------------------------------------

def _student_t_logpdf(e, scale2, nu):
    """log t_nu(e; 0, scale^2), elementwise; nu may be np.inf (Gaussian)."""
    finite = np.isfinite(nu)
    nu_f = np.where(finite, nu, 3.0)
    lt = (gammaln((nu_f + 1) / 2) - gammaln(nu_f / 2) - 0.5 * np.log(nu_f * np.pi * scale2)
          - (nu_f + 1) / 2 * np.log1p(e**2 / (nu_f * scale2)))
    lg = -0.5 * (np.log(2 * np.pi * scale2) + e**2 / scale2)
    return np.where(finite, lt, lg)


def imm(y, A, c, u=0.0, p=1 / 62, robust=False, iters=10, q=Q, r=R):
    """Interacting multiple model filter (Blom and Bar-Shalom 1988), outline Section 'IMM'.

    The mode is a Markov chain that flips with probability p at every step; after
    each step the mixture is collapsed to one Gaussian per mode. Start mu = [1/2, 1/2].
    robust=False : each mode runs a Kalman update with R = r (the noise variance).
                   u is ignored. Method name imm_p{p}.
    robust=True  : each mode runs vb_update with nu = 1/u, and its mode likelihood is
                   the Student-t density with scale^2 = c^T P^- c + r_nu (an approximation:
                   the exact predictive is not Student-t). Rows with u = 0 are the
                   Gaussian IMM exactly. Method name rimm_p{p}.
    Returns {"x_hat": (J, T, 2), "p_b": (J, T)}.
    """
    y, A, c = np.asarray(y, float), np.asarray(A, float), np.asarray(c, float)
    J, T = y.shape
    u = np.broadcast_to(np.asarray(u, float), (J,))
    with np.errstate(divide="ignore"):
        nu = np.where(u > 0, 1.0 / u, np.inf)[:, None]        # (J, 1): broadcasts over modes
    r_nu = np.where(np.isfinite(nu), r * (1.0 - 2.0 * u[:, None]), r)
    Pi = np.array([[1 - p, p], [p, 1 - p]])                   # Pi[i, j] = P(s_t = j | s_{t-1} = i)

    mu = np.full((J, 2), 0.5)
    m = np.zeros((J, 2, 2))                                   # (J, mode, 2)
    P = np.broadcast_to(np.eye(2), (J, 2, 2, 2)).copy()       # (J, mode, 2, 2)
    x_hat, p_b = np.zeros((J, T, 2)), np.zeros((J, T))
    for k in range(T):
        # Mix: starting point for each mode j from both filters i.
        cbar = mu @ Pi                                        # (J, j)
        w_ij = mu[:, :, None] * Pi[None] / cbar[:, None, :]   # (J, i, j) = mu_{i|j}
        m0 = np.einsum("jik,jia->jka", w_ij, m)               # (J, mode j, 2)
        d = m[:, :, None, :] - m0[:, None, :, :]              # (J, i, j, 2)
        P0 = np.einsum("jik,jiab->jkab", w_ij, P) + np.einsum(
            "jik,jika,jikb->jkab", w_ij, d, d)

        # Filter: each mode predicts with its own A_j, then updates.
        mp, Pp = kf_predict(m0, P0, A, q)                     # A is (J, mode, 2, 2)
        yk, cm = y[:, k, None], c[:, None]
        if robust:
            e = yk - np.einsum("jma,ja->jm", mp, c)
            scale2 = np.einsum("ja,jmab,jb->jm", c, Pp, c) + r_nu
            logL = _student_t_logpdf(e, scale2, nu)
            m, P, _ = vb_update(mp, Pp, yk, cm, nu, r, iters)
        else:
            m, P, logL = kf_update(mp, Pp, yk, cm, r)

        # Reweight the mode probabilities.
        lw = logL + np.log(cbar)
        lw -= lw.max(1, keepdims=True)
        mu = np.exp(lw)
        mu /= mu.sum(1, keepdims=True)

        x_hat[:, k] = np.einsum("jm,jma->ja", mu, m)
        p_b[:, k] = mu[:, 1]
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

"""Data generator for the robust-filtering project.

Implements the data contract in README.md (Sections 1-3). Every array
uses the keys, shapes, dtypes and indexing defined there:

    y[:, k]   = y_{k+1}            (J, T)
    x[:, k]   = x_k, incl. x_0      (J, T+1, 2)
    s[:, k]   = s_{k+1}, 0=a, 1=b   (J, T)
    tau       = 1-based switch time, -1 if none
    lam[:, k] = lambda_{k+1}        (J, T)

Mode s_t produces x_t. r is always the measurement noise VARIANCE;
the Student-t squared scale is r_nu = r (nu - 2) / nu = r (1 - 2u), u = 1/nu.
"""

import numpy as np

VERSION = "3"   # 3: both modes damped rotations, angles 0-60 deg, >= 30 deg apart

Q = 0.05          # process noise variance (per component)
R = 0.1           # measurement noise variance, the same for every nu
T = 60            # sequence length
RHO_MIN, RHO_MAX = 0.8, 0.98         # damping: eigenvalue modulus
PHI_MAX = np.pi / 3                  # rotation per step in [0, 60 deg]
PHI_GAP = np.pi / 6                  # the two modes rotate >= 30 deg/step apart
TAU_MIN, TAU_MAX = 15, 45          # switch time, inclusive, 1-based
P_GAUSS, U_MAX = 0.2, 1.0 / 3.0    # training mix for u = 1/nu
TRAIN_SEED_MIN = 10_000            # training seeds never overlap test/val seeds


def rotation(phi):
    """Rotation matrices for an array of angles: (...,) -> (..., 2, 2)."""
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def sample_A_pair(rng, J):
    """J pairs of dynamics matrices, (J, 2, 2, 2): A[:, 0] = A_a, A[:, 1] = A_b.

    Each mode is a damped rotation rho * R(phi), with rho ~ U[RHO_MIN, RHO_MAX]
    and phi ~ U[0, PHI_MAX], drawn independently for the two modes and redrawn
    until |phi_a - phi_b| >= PHI_GAP. Eigenvalues are rho * exp(+-i phi): smooth,
    physical trajectories (no sign flips), and two modes that are clearly
    different, so a switch is detectable within a few steps.
    """
    phi = rng.uniform(0.0, PHI_MAX, (J, 2))
    bad = np.abs(phi[:, 0] - phi[:, 1]) < PHI_GAP
    while bad.any():
        phi[bad] = rng.uniform(0.0, PHI_MAX, (bad.sum(), 2))
        bad = np.abs(phi[:, 0] - phi[:, 1]) < PHI_GAP
    rho = rng.uniform(RHO_MIN, RHO_MAX, (J, 2))
    return rho[..., None, None] * rotation(phi)


def sample_u(rng, J):
    """Training distribution of u = 1/nu: 0 w.p. P_GAUSS, else U[0, U_MAX]."""
    u = rng.uniform(0.0, U_MAX, J)
    u[rng.random(J) < P_GAUSS] = 0.0
    return u


def student_t_noise(rng, u, T, r=R):
    """Fixed-variance Student-t noise, Var = r for every nu.

    v = sqrt(r_nu) * eps / sqrt(lam), lam ~ Gamma(nu/2, rate nu/2), r_nu = r (1 - 2u).
    numpy's gamma takes a SCALE, so scale = 2/nu = 2u. lam = 1 where u = 0.
    Returns v, lam, both (J, T).
    """
    J = len(u)
    eps = rng.standard_normal((J, T))
    lam = np.ones((J, T))
    heavy = u > 0
    if heavy.any():
        uh = u[heavy][:, None]
        lam[heavy] = rng.gamma(1.0 / (2.0 * uh), 2.0 * uh, size=(heavy.sum(), T))
    r_nu = r * (1.0 - 2.0 * u)
    v = np.sqrt(r_nu)[:, None] * eps / np.sqrt(lam)
    return v, lam


def generate(J, rng, nu=None, switch="prior", q=Q, r=R, T=T):
    """Generate J sequences as a dict with exactly the README Section 3 keys.

    rng    : np.random.Generator, or an int seed (stored under 'seed').
    nu     : None -> u drawn from the training mix; a float fixes it (np.inf = Gaussian).
    switch : "prior" -> no switch w.p. 1/2, else tau ~ U{15..45};
             "none"  -> tau = -1 for every sequence (injection sets).
    """
    seed = -1
    if not isinstance(rng, np.random.Generator):
        seed = int(rng)
        rng = np.random.default_rng(seed)

    # dynamics and measurement vector
    A = sample_A_pair(rng, J)                                         # (J, 2, 2, 2)
    theta = rng.uniform(0.0, 2.0 * np.pi, J)
    c = np.stack([np.cos(theta), np.sin(theta)], axis=1)              # (J, 2)

    # tail parameter
    if nu is None:
        u = sample_u(rng, J)
    else:
        if not nu > 2:
            raise ValueError("nu must be > 2 (finite variance)")
        u = np.full(J, 0.0 if np.isinf(nu) else 1.0 / nu)
    with np.errstate(divide="ignore"):
        nu_arr = np.where(u > 0, 1.0 / np.where(u > 0, u, 1.0), np.inf)

    # regime switch
    s0 = rng.integers(0, 2, J)
    if switch == "prior":
        has_switch = rng.random(J) < 0.5
        tau = np.where(has_switch, rng.integers(TAU_MIN, TAU_MAX + 1, J), -1)
    elif switch == "none":
        tau = np.full(J, -1)
    else:
        raise ValueError(f"unknown switch option {switch!r}")
    t = np.arange(1, T + 1)[None, :]                                  # 1-based time
    switched = (tau[:, None] > 0) & (t >= tau[:, None])
    s = np.where(switched, 1 - s0[:, None], s0[:, None]).astype(np.int8)

    # state and observations
    A_path = A[np.arange(J)[:, None], s]                              # (J, T, 2, 2)
    x = np.empty((J, T + 1, 2))
    x[:, 0] = rng.standard_normal((J, 2))
    w = np.sqrt(q) * rng.standard_normal((J, T, 2))
    for k in range(T):
        x[:, k + 1] = np.einsum("jab,jb->ja", A_path[:, k], x[:, k]) + w[:, k]
    v, lam = student_t_noise(rng, u, T, r)
    y = np.einsum("ji,jti->jt", c, x[:, 1:]) + v

    return {
        "y": y, "x": x, "s": s, "tau": tau.astype(np.int64), "lam": lam,
        "A": A, "c": c, "nu": nu_arr, "u": u,
        "q": np.float64(q), "r": np.float64(r), "T": np.int64(T),
        "seed": np.int64(seed), "version": np.str_(VERSION),
    }


def a_path(batch):
    """(J, T, 2, 2): A_path[:, k] = A_{s_{k+1}}, the matrix that produced x_{k+1}."""
    A, s = batch["A"], batch["s"]
    return A[np.arange(A.shape[0])[:, None], s]


def make_tokens(batch, dtype=np.float32):
    """(J, T, 12) transformer tokens: [y_t, vec(A_a), vec(A_b), c, 1/nu].

    vec is row-major (numpy reshape), A_a first. Parameters repeat on every token.
    y is NOT clipped or normalised.
    """
    y, A, c, u = batch["y"], batch["A"], batch["c"], batch["u"]
    J, T = y.shape
    params = np.concatenate([A.reshape(J, 8), c, u[:, None]], axis=1)        # (J, 11)
    tokens = np.concatenate(
        [y[:, :, None], np.broadcast_to(params[:, None, :], (J, T, 11))], axis=2)
    return tokens.astype(dtype)


def inject(y, a, t_o=30, r=R):
    """Copy of y with an outlier of a noise standard deviations added at 1-based time t_o."""
    y_inj = np.array(y, copy=True)
    y_inj[..., t_o - 1] += a * np.sqrt(r)
    return y_inj


def train_stream(batch_size, seed=TRAIN_SEED_MIN, nu=None):
    """Endless fresh training batches from the training distribution.

    Yields (tokens, batch): tokens is (B, T, 12) float32; batch is the full dict
    (targets: batch["x"][:, 1:] for the state head, batch["s"] for the mode head).
    """
    if seed < TRAIN_SEED_MIN:
        raise ValueError(f"training seeds must be >= {TRAIN_SEED_MIN}")
    rng = np.random.default_rng(seed)
    while True:
        batch = generate(batch_size, rng, nu=nu)
        yield make_tokens(batch), batch


def save(path, batch, **extra):
    """Save a batch (plus any extra keys, e.g. t_o, a_grid) as compressed .npz."""
    np.savez_compressed(path, **batch, **extra)


def load(path):
    """Load a .npz batch into a plain dict of arrays (no pickle)."""
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

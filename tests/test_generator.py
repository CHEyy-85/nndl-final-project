"""Checks from README Section 7. Run from the repo root:  python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import generator as g  # noqa: E402

KEYS = {"y", "x", "s", "tau", "lam", "A", "c", "nu", "u",
        "q", "r", "T", "seed", "version"}


@pytest.fixture(scope="module")
def train_batch():
    return g.generate(20_000, 12345)


def test_keys_shapes_dtypes(train_batch):
    b, J, T = train_batch, 20_000, g.T
    assert set(b) == KEYS
    assert b["y"].shape == (J, T) and b["y"].dtype == np.float64
    assert b["x"].shape == (J, T + 1, 2)
    assert b["s"].shape == (J, T) and b["s"].dtype == np.int8
    assert b["tau"].shape == (J,) and b["tau"].dtype == np.int64
    assert b["lam"].shape == (J, T)
    assert b["A"].shape == (J, 2, 2, 2)
    assert b["c"].shape == (J, 2)
    assert b["nu"].shape == b["u"].shape == (J,)
    assert b["seed"] == 12345


def test_r_nu_conversion():
    # the most likely bug: using r instead of r_nu
    for nu in [3.0, 5.0, 10.0]:
        u = np.array([1.0 / nu])
        r_nu = g.R * (1 - 2 * u[0])
        assert np.isclose(r_nu, g.R * (nu - 2) / nu)
        assert np.isclose(r_nu * nu / (nu - 2), g.R)          # Var = r


@pytest.mark.parametrize("nu", [3.0, 5.0, 10.0, np.inf])
def test_noise_variance_and_scale(nu):
    rng = np.random.default_rng(7)
    u = np.full(4000, 0.0 if np.isinf(nu) else 1.0 / nu)
    v, lam = g.student_t_noise(rng, u, 250)
    v = v.ravel()
    if np.isinf(nu):
        assert np.all(lam == 1.0)
        assert abs(v.var() / g.R - 1) < 0.01
        return
    # median |v| matches a Student-t with scale sqrt(r_nu) (robust at nu = 3)
    scale = np.sqrt(g.R * (nu - 2) / nu)
    expected = scale * stats.t.ppf(0.75, nu)
    assert abs(np.median(np.abs(v)) / expected - 1) < 0.01
    # variance = r (loose at low nu: infinite fourth moment)
    tol = {3.0: 0.15, 5.0: 0.03, 10.0: 0.02}[nu]
    assert abs(v.var() / g.R - 1) < tol
    # KS test against the exact distribution on a subsample
    assert stats.kstest(v[:20000] / scale, stats.t(nu).cdf).pvalue > 1e-3


def test_lam_one_iff_gaussian(train_batch):
    b = train_batch
    gauss = np.isinf(b["nu"])
    assert np.all(b["u"][gauss] == 0) and np.all(b["u"][~gauss] > 0)
    assert np.all(b["lam"][gauss] == 1.0)
    assert np.all(b["lam"][~gauss] != 1.0)
    assert abs(gauss.mean() - g.P_GAUSS) < 0.02
    assert b["nu"][~gauss].min() >= 3.0


def test_switch_consistency(train_batch):
    b = train_batch
    tau, s = b["tau"], b["s"]
    assert set(np.unique(tau)) <= set(range(15, 46)) | {-1}
    assert abs((tau == -1).mean() - 0.5) < 0.02
    assert abs(s[:, 0].mean() - 0.5) < 0.02
    for j in np.flatnonzero(tau > 0)[:2000]:
        assert np.all(s[j, :tau[j] - 1] == s[j, 0])
        assert np.all(s[j, tau[j] - 1:] == 1 - s[j, 0])
    for j in np.flatnonzero(tau == -1)[:2000]:
        assert np.all(s[j] == s[j, 0])
    no = g.generate(500, 1, switch="none")
    assert np.all(no["tau"] == -1)


def test_c_and_A(train_batch):
    b = train_batch
    assert np.allclose(np.linalg.norm(b["c"], axis=1), 1.0)
    mods = np.abs(np.linalg.eigvals(b["A"]))                    # (J, 2, 2)
    assert mods.max() <= g.RHO_MAX + 1e-9 and mods.min() >= g.RHO_MIN - 1e-9
    # every mode is a damped rotation rho * R(phi): A = [[a, -b], [b, a]]
    A = b["A"]
    assert np.allclose(A[..., 0, 0], A[..., 1, 1]) and np.allclose(A[..., 0, 1], -A[..., 1, 0])
    phi = np.arctan2(A[..., 1, 0], A[..., 0, 0])                 # (J, 2)
    assert phi.min() >= -1e-12 and phi.max() <= g.PHI_MAX + 1e-12
    assert np.all(np.abs(phi[:, 0] - phi[:, 1]) >= g.PHI_GAP - 1e-12)
    # no sign flips: eigenvalues have non-negative real part
    assert np.all(np.linalg.eigvals(A).real >= 0)
    # A_a and A_b are exchangeable: same angle distribution for both slots
    assert abs(phi[:, 0].mean() - phi[:, 1].mean()) < 0.01


def test_dynamics_and_observation(train_batch):
    b = train_batch
    Ap = g.a_path(b)
    w = b["x"][:, 1:] - np.einsum("jtab,jtb->jta", Ap, b["x"][:, :-1])
    assert abs(w.var() / g.Q - 1) < 0.01 and abs(w.mean()) < 0.005
    v = b["y"] - np.einsum("ji,jti->jt", b["c"], b["x"][:, 1:])
    assert abs(v.var() / g.R - 1) < 0.1
    assert np.allclose(b["x"][:, 0].var(0), 1.0, atol=0.05)


def clairvoyant_kf(b):
    """Clairvoyant KF (told the mode path), R = r. Returns x_hat (J,T,2), trace P (J,T)."""
    J, T = b["y"].shape
    Ap, c, q, r = g.a_path(b), b["c"], float(b["q"]), float(b["r"])
    m, P = np.zeros((J, 2)), np.tile(np.eye(2), (J, 1, 1))
    xh, trP = np.empty((J, T, 2)), np.empty((J, T))
    for k in range(T):
        A = Ap[:, k]
        m = np.einsum("jab,jb->ja", A, m)
        P = A @ P @ A.transpose(0, 2, 1) + q * np.eye(2)
        Pc = np.einsum("jab,jb->ja", P, c)
        S = np.einsum("ja,ja->j", c, Pc) + r
        K = Pc / S[:, None]
        m = m + K * (b["y"][:, k] - np.einsum("ja,ja->j", c, m))[:, None]
        P = P - np.einsum("ja,jb->jab", K, Pc)
        xh[:, k], trP[:, k] = m, np.trace(P, axis1=1, axis2=2)
    return xh, trP


@pytest.mark.parametrize("nu", [np.inf, 3.0])
def test_clairvoyant_kf_mse_matches_trace_P(nu):
    # The KF is linear, so its MSE depends only on second moments: it must match
    # trace(P) at every nu if the noise variance really is r (fixed variance).
    b = g.generate(20_000, 99, nu=nu)
    xh, trP = clairvoyant_kf(b)
    mse = ((xh - b["x"][:, 1:]) ** 2).sum(-1).mean()
    assert abs(mse / trP.mean() - 1) < 0.03


def test_tokens_and_injection(train_batch):
    b = {k: v[:5] if np.ndim(v) else v for k, v in train_batch.items()}
    tok = g.make_tokens(b)
    assert tok.shape == (5, g.T, 12) and tok.dtype == np.float32
    assert np.allclose(tok[:, :, 0], b["y"])
    assert np.allclose(tok[:, 3, 1:5], b["A"][:, 0].reshape(5, 4))   # A_a row-major
    assert np.allclose(tok[:, 3, 5:9], b["A"][:, 1].reshape(5, 4))
    assert np.allclose(tok[:, 3, 9:11], b["c"])
    assert np.allclose(tok[:, 3, 11], b["u"])
    yi = g.inject(b["y"], 10.0)
    d = yi - b["y"]
    assert np.allclose(d[:, 29], 10 * np.sqrt(g.R)) and np.count_nonzero(d) == 5


def test_train_stream_and_reproducibility():
    tok, batch = next(g.train_stream(64))
    assert tok.shape == (64, g.T, 12)
    with pytest.raises(ValueError):
        next(g.train_stream(64, seed=1001))
    a, b = g.generate(10, 5), g.generate(10, 5)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_saved_files_if_present():
    root = Path(__file__).resolve().parents[1] / "data"
    files = sorted(root.rglob("*.npz"))
    if not files:
        pytest.skip("test sets not generated yet")
    for p in files:
        d = g.load(p)
        assert KEYS <= set(d)
        if p.name.startswith("inject"):
            assert np.all(d["tau"] == -1) and int(d["t_o"]) == 30
            assert list(d["a_grid"]) == [0, 1, 2, 3, 5, 10, 20]

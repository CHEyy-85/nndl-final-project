"""Checks for src/kalman.py and src/filters.py:  python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import generator as g  # noqa: E402
from src.filters import bank64, imm, kf_clair, mode_histories, rbpf  # noqa: E402
from src.kalman import kf_predict, kf_update, switch_hazard, vb_update  # noqa: E402


def mse(z, x):
    return ((z - x) ** 2).sum(-1).mean()


@pytest.fixture(scope="module")
def gauss_batch():
    return g.generate(150, 4242, nu=np.inf)


@pytest.fixture(scope="module")
def t3_batch():
    return g.generate(300, 4243, nu=3.0)


# ---------------------------------------------------------------- kalman.py

def test_kf_update_matches_textbook():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(2, 2)); P = L @ L.T + np.eye(2)
    m, c, y, Rv = rng.normal(size=2), np.array([0.6, 0.8]), 0.3, 0.1
    S = c @ P @ c + Rv
    K = P @ c / S
    m2, P2, ll = kf_update(m, P, y, c, Rv)
    np.testing.assert_allclose(m2, m + K * (y - c @ m))
    np.testing.assert_allclose(P2, P - np.outer(K, c @ P))
    np.testing.assert_allclose(ll, -0.5 * (np.log(2 * np.pi * S) + (y - c @ m) ** 2 / S))
    A = rng.normal(size=(2, 2))
    m3, P3 = kf_predict(m, P, A, 0.05)
    np.testing.assert_allclose(m3, A @ m)
    np.testing.assert_allclose(P3, A @ P @ A.T + 0.05 * np.eye(2))


def test_hazard_reproduces_prior():
    t = np.arange(1, g.T + 1)
    h = switch_hazard(t)
    assert np.all(h[(t < g.TAU_MIN) | (t > g.TAU_MAX)] == 0)
    surv = np.concatenate([[1.0], np.cumprod(1 - h)])[:-1]     # P(no switch before t)
    p_tau = surv * h                                           # P(switch at t | start mode)
    np.testing.assert_allclose(p_tau[g.TAU_MIN - 1:g.TAU_MAX], 1 / 62)
    np.testing.assert_allclose(np.prod(1 - h), 0.5)


def test_vb_update():
    rng = np.random.default_rng(1)
    L = rng.normal(size=(2, 2)); P = 0.1 * (L @ L.T) + 0.05 * np.eye(2)
    m, c, r = rng.normal(size=2), np.array([0.6, 0.8]), 0.1
    # nu = inf is exactly the Kalman update
    for y in (c @ m + 0.1, c @ m + 5.0):
        mk, Pk, _ = kf_update(m, P, y, c, r)
        mv, Pv, El = vb_update(m, P, y, c, np.inf, r, 10)
        np.testing.assert_allclose(mv, mk); np.testing.assert_allclose(Pv, Pk); assert El == 1.0
    # small residual: E[lambda] > 1; large residual: E[lambda] < 1 and a smaller step than the KF
    _, _, El_small = vb_update(m, P, c @ m + 0.01, c, 3.0, r, 20)
    assert El_small > 1
    y = c @ m + 3.0
    mk, _, _ = kf_update(m, P, y, c, r)
    mv, _, El = vb_update(m, P, y, c, 3.0, r, 20)
    assert El < 0.2 and np.linalg.norm(mv - m) < 0.5 * np.linalg.norm(mk - m)
    # converged: more iterations change nothing
    m50, _, E50 = vb_update(m, P, y, c, 3.0, r, 50)
    m51, _, E51 = vb_update(m, P, y, c, 3.0, r, 51)
    np.testing.assert_allclose(m50, m51, atol=1e-8); np.testing.assert_allclose(E50, E51, atol=1e-8)


# ---------------------------------------------------------------- bank64

def test_histories_cover_generator_paths():
    paths, logp = mode_histories(g.T)
    assert paths.shape == (64, g.T) and len({p.tobytes() for p in paths}) == 64
    np.testing.assert_allclose(np.exp(logp).sum(), 1.0)
    b = g.generate(300, 7, nu=np.inf)
    keys = {p.tobytes() for p in paths.astype(b["s"].dtype)}
    assert all(row.tobytes() in keys for row in b["s"])


# ---------------------------------------------------------------- rbpf

def test_rbpf_shapes_and_reproducible(gauss_batch):
    b = gauss_batch
    out1 = rbpf(b["y"][:7], b["A"][:7], b["c"][:7], b["u"][:7], N=50, seed=3, chunk=3)
    out2 = rbpf(b["y"][:7], b["A"][:7], b["c"][:7], b["u"][:7], N=50, seed=3, chunk=3)
    assert out1["x_hat"].shape == (7, g.T, 2) and out1["p_b"].shape == (7, g.T)
    assert np.all((out1["p_b"] >= 0) & (out1["p_b"] <= 1))
    np.testing.assert_array_equal(out1["x_hat"], out2["x_hat"])


def test_identical_modes_reduce_to_one_kalman_filter(gauss_batch):
    """With A_a = A_b and nu = inf every particle and history is the same KF."""
    b = gauss_batch
    J = 20
    A = np.repeat(b["A"][:J, :1], 2, axis=1)
    y, c = b["y"][:J], b["c"][:J]
    m, P = np.zeros((J, 2)), np.broadcast_to(np.eye(2), (J, 2, 2)).copy()
    kf = np.zeros((J, g.T, 2))
    for k in range(g.T):
        m, P = kf_predict(m, P, A[:, 0], g.Q)
        m, P, _ = kf_update(m, P, y[:, k], c, g.R)
        kf[:, k] = m
    np.testing.assert_allclose(bank64(y, A, c)["x_hat"], kf, atol=1e-10)
    np.testing.assert_allclose(rbpf(y, A, c, 0.0, N=30, seed=0)["x_hat"], kf, atol=1e-10)
    for robust in (False, True):
        np.testing.assert_allclose(imm(y, A, c, 0.0, p=0.05, robust=robust)["x_hat"], kf, atol=1e-10)


def test_rbpf_matches_exact_bank_when_gaussian(gauss_batch):
    """Outline validation 1: at nu = inf the PF equals the 64-history bank up to MC error."""
    b = gauss_batch
    ex = bank64(b["y"], b["A"], b["c"])
    pf = rbpf(b["y"], b["A"], b["c"], b["u"], N=1000, seed=1)
    x = b["x"][:, 1:]
    assert mse(pf["x_hat"], ex["x_hat"]) < 1e-3 * mse(ex["x_hat"], x)
    assert np.abs(pf["p_b"] - ex["p_b"]).mean() < 0.02


def test_rbpf_beats_gaussian_bank_at_nu3(t3_batch):
    """Heavy tails: the Student-t PF must beat the exact-Gaussian bank."""
    b = t3_batch
    x = b["x"][:, 1:]
    m_bank = mse(bank64(b["y"], b["A"], b["c"])["x_hat"], x)
    m_pf = mse(rbpf(b["y"], b["A"], b["c"], b["u"], N=300, seed=2)["x_hat"], x)
    assert m_pf < 0.98 * m_bank


def test_rbpf_runs_on_mixed_tails():
    b = g.generate(40, 11)                                     # training mix of u
    out = rbpf(b["y"], b["A"], b["c"], b["u"], N=100, seed=0)
    assert np.isfinite(out["x_hat"]).all() and np.isfinite(out["p_b"]).all()


# ---------------------------------------------------------------- imm

def test_imm_p0_is_exact_two_filter_bank(gauss_batch):
    """With p = 0 the mixing step does nothing: IMM = exact Bayes over 'stay in a', 'stay in b'."""
    b = gauss_batch
    y, A, c = b["y"], b["A"], b["c"]
    J = len(y)
    m, P = np.zeros((J, 2, 2)), np.broadcast_to(np.eye(2), (J, 2, 2, 2)).copy()
    lp = np.full((J, 2), np.log(0.5)); ref = np.zeros((J, g.T, 2)); pb = np.zeros((J, g.T))
    for k in range(g.T):
        m, P = kf_predict(m, P, A, g.Q)
        m, P, ll = kf_update(m, P, y[:, k, None], c[:, None], g.R)
        lp += ll
        w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        ref[:, k] = np.einsum("jm,jma->ja", w, m); pb[:, k] = w[:, 1]
    out = imm(y, A, c, 0.0, p=0.0)
    np.testing.assert_allclose(out["x_hat"], ref, atol=1e-10)
    np.testing.assert_allclose(out["p_b"], pb, atol=1e-10)


def test_robust_imm_is_imm_when_gaussian(gauss_batch):
    b = gauss_batch
    a = imm(b["y"], b["A"], b["c"], b["u"], p=0.01)
    r = imm(b["y"], b["A"], b["c"], b["u"], p=0.01, robust=True)
    np.testing.assert_allclose(r["x_hat"], a["x_hat"], atol=1e-12)
    np.testing.assert_allclose(r["p_b"], a["p_b"], atol=1e-12)


def test_imm_close_to_exact_bank_when_gaussian(gauss_batch):
    b = gauss_batch
    x = b["x"][:, 1:]
    out = imm(b["y"], b["A"], b["c"], b["u"], p=0.01)
    assert np.all((out["p_b"] >= 0) & (out["p_b"] <= 1))
    assert mse(out["x_hat"], x) < 1.03 * mse(bank64(b["y"], b["A"], b["c"])["x_hat"], x)


def test_robust_imm_beats_imm_at_nu3(t3_batch):
    b = t3_batch
    x = b["x"][:, 1:]
    m_imm = mse(imm(b["y"], b["A"], b["c"], b["u"], p=0.01)["x_hat"], x)
    m_rimm = mse(imm(b["y"], b["A"], b["c"], b["u"], p=0.01, robust=True)["x_hat"], x)
    assert m_rimm < 0.98 * m_imm


def test_robust_imm_runs_on_mixed_tails():
    b = g.generate(40, 12)
    out = imm(b["y"], b["A"], b["c"], b["u"], p=0.01, robust=True)
    assert np.isfinite(out["x_hat"]).all() and np.isfinite(out["p_b"]).all()


def test_kf_clair_is_bank_restricted_to_the_true_path(gauss_batch):
    """With the true path's history forced, the bank's weighted mean is that history's KF."""
    b = gauss_batch
    out = kf_clair(b["y"], b["A"], b["c"], b["s"])["x_hat"]
    J = len(b["y"])
    m, P = np.zeros((J, 2)), np.broadcast_to(np.eye(2), (J, 2, 2)).copy()
    for k in range(g.T):
        A_k = b["A"][np.arange(J), b["s"][:, k]]
        m, P = kf_predict(m, P, A_k, b["q"])
        m, P, _ = kf_update(m, P, b["y"][:, k], b["c"], b["r"])
        assert np.allclose(out[:, k], m)
    # told the mode, it beats the exact Bayes bank that is not
    e = lambda xh: ((xh - b["x"][:, 1:]) ** 2).sum(-1).mean()
    assert e(out) < e(bank64(b["y"], b["A"], b["c"])["x_hat"])

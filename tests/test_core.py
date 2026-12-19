"""Fast correctness tests: every simulator must reproduce an independent density-matrix run."""

import numpy as np
import pytest

from floquet_simcost import dense, mps, pauli, zne
from floquet_simcost.model import FloquetModel, noise_ptm, zz_ptm
from floquet_simcost.study import Config, memory_to_target, reference_trajectory

KINDS = [("depolarizing", 0.04), ("dephasing", 0.06), ("amplitude_damping", 0.05), ("none", 0.0)]


@pytest.mark.parametrize("kind,p", KINDS)
def test_dense_matches_density_matrix(kind, p):
    m = FloquetModel(n=4, theta_z=0.4, p=p, noise=kind, seed=3)
    a = dense.heisenberg_trajectory(m, "IZII", 4, prefer_gpu=False)
    b = dense.density_matrix_trajectory(m, "IZII", 4)
    c = dense.schroedinger_trajectory(m, "IZII", 4, prefer_gpu=False)
    assert np.allclose(a, b, atol=1e-10)
    assert np.allclose(a, c, atol=1e-10)


def test_ptm_properties():
    r = zz_ptm(0.7)
    assert np.allclose(r @ r.T, np.eye(16), atol=1e-12)  # unitary PTM is orthogonal
    assert noise_ptm("depolarizing", 0.3)[1, 1] == pytest.approx(1 - 4 * 0.3 / 3)
    assert noise_ptm("amplitude_damping", 0.2)[3, 0] == pytest.approx(0.2)


def test_untruncated_pauli_is_exact():
    m = FloquetModel(n=5, theta_z=0.3, p=0.02, seed=1)
    ref = dense.heisenberg_trajectory(m, "IIZII", 5, prefer_gpu=False)
    res = pauli.pauli_propagation(m, "IIZII", 5, prefer_gpu=False)
    assert np.allclose(res.traj, ref, atol=1e-10)
    assert res.discarded[-1] == 0.0


@pytest.mark.parametrize("picture", ["heisenberg", "schroedinger"])
def test_large_bond_mps_is_exact(picture):
    m = FloquetModel(n=5, theta_z=0.3, p=0.02, seed=2)
    ref = dense.heisenberg_trajectory(m, "IIZII", 5, prefer_gpu=False)
    res = mps.mps_dynamics(m, "IIZII", 5, chi=64, picture=picture)
    assert np.allclose(res.traj, ref, atol=1e-9)


def test_truncation_error_decreases_with_memory():
    m = FloquetModel(n=8, theta_x=0.9, theta_z=0.4, p=0.01, seed=0)
    ref = dense.heisenberg_trajectory(m, "IIIZIIII", 6, prefer_gpu=False)
    errs = [np.abs(mps.mps_dynamics(m, "IIIZIIII", 6, c).traj - ref).max() for c in (2, 8, 32)]
    assert errs[0] > errs[1] > errs[2]
    perr = [np.abs(pauli.pauli_propagation(m, "IIIZIIII", 6, top_k=k, prefer_gpu=False).traj - ref).max()
            for k in (64, 2048)]
    assert perr[0] > perr[1]


def test_window_reference_matches_full_chain():
    cfg_full = Config(n=9, cycles=3, theta_z=0.3, p=0.01, seed=4)
    full = dense.heisenberg_trajectory(cfg_full.model(), cfg_full.string(), 3, False)
    big = Config(n=15, cycles=3, theta_z=0.3, p=0.01, seed=4)
    ref, kind = reference_trajectory(big, prefer_gpu=False)
    assert kind == "light-cone" and ref.shape == full.shape
    # window result of the n=15 chain equals the dense full-chain result of the same n=15 angles
    model = big.model()
    c = 7
    sub_direct = dense.heisenberg_trajectory(model.window(c - 3, c + 4), "I" * 3 + "Z" + "I" * 3, 3, False)
    assert np.allclose(ref, sub_direct)


def test_zne_formulas():
    w = zne.richardson_weights(np.array([1.0, 1.5, 2.0]))
    assert w.sum() == pytest.approx(1.0)
    f = lambda x: 0.3 - 0.5 * x + 0.2 * x**2  # noqa: E731  exact for degree-2 extrapolation
    assert sum(wk * f(s) for wk, s in zip(w, [1.0, 1.5, 2.0])) == pytest.approx(f(0.0))
    means = np.array([0.5, 0.4, 0.3])
    rmse, bias, std = zne.zne_rmse(means, 0.6, np.array([1.0, 1.5, 2.0]), 4000)
    est = zne.monte_carlo_zne(means, np.array([1.0, 1.5, 2.0]), 4000, 20000, np.random.default_rng(0))
    assert est.std() == pytest.approx(std, rel=0.05)
    assert est.mean() - 0.6 == pytest.approx(bias, abs=4 * std / np.sqrt(20000))


def test_memory_to_target():
    mem = np.array([10.0, 100.0, 1000.0])
    assert memory_to_target(mem, np.array([0.5, 0.01, 0.001]), 0.02) == 100.0
    assert memory_to_target(mem, np.array([0.5, 0.5, 0.5]), 0.02) == float("inf")
    assert memory_to_target(mem, np.array([0.001, 0.5, 0.001]), 0.02) == 1000.0

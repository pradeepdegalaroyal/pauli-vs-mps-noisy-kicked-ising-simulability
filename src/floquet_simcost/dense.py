"""Exact reference: dense Pauli-vector evolution (4^n real coefficients) with torch.

Used as ground truth for n <= 12 and, in the tests, validated against an independent
density-matrix simulation built from Kraus operators.
"""

from __future__ import annotations

import numpy as np
import torch

from .model import FloquetModel, initial_state_vector, pauli_label


def _device(prefer_gpu: bool) -> torch.device:
    return torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")


def _apply_site(v: torch.Tensor, mat: torch.Tensor, i: int, n: int) -> torch.Tensor:
    shape = (4**i, 4, 4 ** (n - i - 1))
    return torch.einsum("ab,ibj->iaj", mat, v.reshape(shape)).reshape(-1)


def _apply_bond(v: torch.Tensor, mat: torch.Tensor, i: int, n: int) -> torch.Tensor:
    shape = (4**i, 16, 4 ** (n - i - 2))
    return torch.einsum("ab,ibj->iaj", mat, v.reshape(shape)).reshape(-1)


def _product_vector(locals_: list[np.ndarray], dev: torch.device) -> torch.Tensor:
    v = torch.ones(1, dtype=torch.float64, device=dev)
    for loc in locals_:
        v = torch.kron(v, torch.as_tensor(loc, dtype=torch.float64, device=dev))
    return v


def observable_vector(n: int, string: str, dev: torch.device) -> torch.Tensor:
    """Coefficient vector of a single Pauli string, e.g. 'IIZIII'."""
    assert len(string) == n
    return _product_vector([np.eye(4)[c] for c in pauli_label(string)], dev)


def heisenberg_trajectory(model: FloquetModel, string: str, cycles: int,
                          prefer_gpu: bool = True) -> np.ndarray:
    """<O(t)> for t = 0..cycles by repeated application of the adjoint Floquet map."""
    n = model.n
    dev = _device(prefer_gpu)
    sites = [torch.as_tensor(m, dtype=torch.float64, device=dev) for m in model.single_site_heisenberg()]
    bonds = [torch.as_tensor(m.T, dtype=torch.float64, device=dev) for m in model.zz_maps()]
    r0 = _product_vector([initial_state_vector()] * n, dev)
    o = observable_vector(n, string, dev)
    out = [float(o @ r0)]
    for _ in range(cycles):
        for i in range(n):
            o = _apply_site(o, sites[i], i, n)
        for i in range(n - 1):
            o = _apply_bond(o, bonds[i], i, n)
        out.append(float(o @ r0))
    return np.array(out)


def schroedinger_trajectory(model: FloquetModel, string: str, cycles: int,
                            prefer_gpu: bool = True) -> np.ndarray:
    """Same quantity evolved forward on the state vector (cross-check of the Heisenberg run)."""
    n = model.n
    dev = _device(prefer_gpu)
    sites = [torch.as_tensor(m, dtype=torch.float64, device=dev) for m in model.single_site_schroedinger()]
    bonds = [torch.as_tensor(m, dtype=torch.float64, device=dev) for m in model.zz_maps()]
    r = _product_vector([initial_state_vector()] * n, dev)
    o = observable_vector(n, string, dev)
    out = [float(o @ r)]
    for _ in range(cycles):
        for i in range(n - 1):
            r = _apply_bond(r, bonds[i], i, n)
        for i in range(n):
            r = _apply_site(r, sites[i], i, n)
        out.append(float(o @ r))
    return np.array(out)


# ---------------------------------------------------------------------------------------
# Independent density-matrix reference (Kraus channels), used only in tests (n <= 6).
# ---------------------------------------------------------------------------------------
def _kraus(kind: str, p: float) -> list[np.ndarray]:
    from .model import PX, PY, PZ, I2
    if kind == "none" or p == 0:
        return [I2]
    if kind == "depolarizing":
        return [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * q for q in (PX, PY, PZ)]
    if kind == "dephasing":
        return [np.sqrt(1 - p) * I2, np.sqrt(p) * PZ]
    if kind == "amplitude_damping":
        return [np.array([[1, 0], [0, np.sqrt(1 - p)]], dtype=complex),
                np.array([[0, np.sqrt(p)], [0, 0]], dtype=complex)]
    raise ValueError(kind)


def density_matrix_trajectory(model: FloquetModel, string: str, cycles: int) -> np.ndarray:
    """Full density-matrix simulation of the same noisy circuit (independent code path)."""
    from .model import PAULIS, PZ, PX
    n = model.n
    dim = 2**n

    def embed(op: np.ndarray, site: int) -> np.ndarray:
        mats = [np.eye(2, dtype=complex)] * n
        mats[site] = op
        out = np.eye(1, dtype=complex)
        for m in mats:
            out = np.kron(out, m)
        return out

    def expm_pauli(theta: float, gen: np.ndarray) -> np.ndarray:
        return np.cos(theta / 2) * np.eye(dim) - 1j * np.sin(theta / 2) * gen

    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    rho = np.outer(psi, psi.conj())
    kr = _kraus(model.noise, model.p)
    obs = np.eye(1, dtype=complex)
    for c in string:
        obs = np.kron(obs, PAULIS["IXYZ".index(c)])
    out = [float(np.real(np.trace(obs @ rho)))]
    for _ in range(cycles):
        for i in range(n - 1):
            u = expm_pauli(model.j_angles[i], embed(PZ, i) @ embed(PZ, i + 1))
            rho = u @ rho @ u.conj().T
        for layer in range(2):
            if layer == 1:
                for i in range(n):
                    u = expm_pauli(model.x_angles[i], embed(PX, i)) @ expm_pauli(model.z_angles[i], embed(PZ, i))
                    rho = u @ rho @ u.conj().T
            for i in range(n):
                rho = sum(embed(k, i) @ rho @ embed(k, i).conj().T for k in kr)
        out.append(float(np.real(np.trace(obs @ rho))))
    return np.array(out)

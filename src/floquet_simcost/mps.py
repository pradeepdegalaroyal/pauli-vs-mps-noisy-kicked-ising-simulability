"""Operator-space matrix product simulation of the noisy Floquet map (physical dimension 4).

``picture="heisenberg"`` evolves the observable coefficient vector with the adjoint map
(matrix product operator, MPO); ``picture="schroedinger"`` evolves the Pauli expectation vector
of the state (matrix product density operator, MPDO).  Both use identical truncated TEBD
sweeps with the orthogonality centre moving through the chain, so every discarded singular
value is an exact norm contribution.  Memory = stored real numbers (peak over the run).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from .model import FloquetModel, initial_state_vector, pauli_label


@dataclass
class MPSResult:
    traj: np.ndarray
    peak_words: int
    max_bond: int
    discarded: np.ndarray
    seconds: float = 0.0

    @property
    def memory_words(self) -> int:
        return self.peak_words


def _svd(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return sla.svd(mat, full_matrices=False, lapack_driver="gesdd")
    except (np.linalg.LinAlgError, ValueError):
        return sla.svd(mat, full_matrices=False, lapack_driver="gesvd")


def _words(tensors: list[np.ndarray]) -> int:
    return int(sum(t.size for t in tensors))


def _contract(tensors: list[np.ndarray], locals_: list[np.ndarray]) -> float:
    env = np.ones((1,))
    for t, v in zip(tensors, locals_):
        env = np.einsum("l,lpr,p->r", env, t, v)
    return float(env[0])


def mps_dynamics(model: FloquetModel, string: str, cycles: int, chi: int,
                 picture: str = "heisenberg", cutoff: float = 1e-14) -> MPSResult:
    """Truncated operator-MPS evolution of one observable for ``cycles`` Floquet cycles."""
    n = model.n
    t0 = time.perf_counter()
    heis = picture == "heisenberg"
    if heis:
        sites = [np.asarray(m) for m in model.single_site_heisenberg()]
        bonds = [m.T.reshape(4, 4, 4, 4) for m in model.zz_maps()]
        start = [np.eye(4)[c] for c in pauli_label(string)]
        readout = [initial_state_vector()] * n
    else:
        sites = [np.asarray(m) for m in model.single_site_schroedinger()]
        bonds = [m.reshape(4, 4, 4, 4) for m in model.zz_maps()]
        start = [initial_state_vector()] * n
        readout = [np.eye(4)[c] for c in pauli_label(string)]
    tens = [v.reshape(1, 4, 1).astype(float) for v in start]
    traj = [_contract(tens, readout)]
    disc, lost_total, peak, max_bond = [0.0], 0.0, _words(tens), 1

    def sweep_bonds(tens: list[np.ndarray]) -> float:
        """Left-to-right gate sweep; centre starts at site 0 and ends at site n-1."""
        lost = 0.0
        for i in range(n - 1):
            a, b = tens[i], tens[i + 1]
            theta = np.einsum("lpm,mqr->lpqr", a, b)
            theta = np.einsum("abpq,lpqr->labr", bonds[i], theta)
            cl, cr = theta.shape[0], theta.shape[3]
            u, s, vh = _svd(theta.reshape(cl * 4, 4 * cr))
            tot = float((s**2).sum())
            keep = min(chi, int((s > cutoff * s[0]).sum())) if s[0] > 0 else 1
            keep = max(keep, 1)
            if keep < len(s) and tot > 0:
                lost += float((s[keep:] ** 2).sum()) / tot
            u, s, vh = u[:, :keep], s[:keep], vh[:keep]
            tens[i] = u.reshape(cl, 4, keep)
            tens[i + 1] = (s[:, None] * vh).reshape(keep, 4, cr)
        return lost

    def sweep_sites(tens: list[np.ndarray]) -> None:
        """Right-to-left single-site sweep (applied at the centre); centre ends at site 0."""
        for i in range(n - 1, -1, -1):
            t = np.einsum("ab,lbr->lar", sites[i], tens[i])
            if i > 0:
                cl, _, cr = t.shape
                q, r = np.linalg.qr(t.reshape(cl, 4 * cr).T)  # t = r^T q^T  (right-isometry q^T)
                tens[i] = q.T.reshape(-1, 4, cr)
                tens[i - 1] = np.einsum("lpm,mk->lpk", tens[i - 1], r.T)
            else:
                tens[i] = t

    def move_centre_to_end(tens: list[np.ndarray]) -> None:
        """Make sites 0..n-2 left-isometric with the centre on site n-1 (initial gauge)."""
        for i in range(n - 1):
            cl, _, cr = tens[i].shape
            q, r = np.linalg.qr(tens[i].reshape(cl * 4, cr))
            tens[i] = q.reshape(cl, 4, -1)
            tens[i + 1] = np.einsum("km,mpr->kpr", r, tens[i + 1])

    if heis:
        move_centre_to_end(tens)
    for _ in range(cycles):
        if heis:  # single-site maps first (right to left), then ZZ^T (left to right)
            sweep_sites(tens)
            lost = sweep_bonds(tens)
        else:     # ZZ first, then single-site maps; centre must sit at site 0 for the ZZ sweep
            lost = sweep_bonds(tens)
            sweep_sites(tens)
        lost_total += lost
        peak = max(peak, _words(tens))
        max_bond = max(max_bond, max(t.shape[2] for t in tens))
        traj.append(_contract(tens, readout))
        disc.append(lost_total)
    return MPSResult(np.array(traj), peak, max_bond, np.array(disc), time.perf_counter() - t0)

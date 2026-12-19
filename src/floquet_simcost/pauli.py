"""Sparse Pauli propagation in the Heisenberg picture with Top-K or weight truncation.

An operator is stored as parallel tensors ``keys`` (int64, two bits per qubit, local code
0=I 1=X 2=Y 3=Z) and ``coef`` (float64).  Every local gate is applied through its 4x4 (single
site) or 16x16 (bond) matrix; equal strings are merged; then the representation is truncated.
Memory is counted as 2 stored words per string (one packed key + one coefficient).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .model import FloquetModel, initial_state_vector, pauli_label

MAX_QUBITS = 31


@dataclass
class PauliResult:
    traj: np.ndarray            # <O(t)>, t = 0..cycles
    peak_strings: int           # maximum number of strings stored after truncation
    discarded: np.ndarray       # cumulative discarded squared coefficient norm, per cycle
    seconds: float = 0.0
    n_strings: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def memory_words(self) -> int:
        return 2 * self.peak_strings


def _pack(codes: list[int]) -> int:
    key = 0
    for i, c in enumerate(codes):
        key |= c << (2 * i)
    return key


def _weights(keys: torch.Tensor, n: int) -> torch.Tensor:
    w = torch.zeros_like(keys)
    for i in range(n):
        w += ((keys >> (2 * i)) & 3 != 0).to(keys.dtype)
    return w


def _merge(keys: torch.Tensor, coef: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    uniq, inv = torch.unique(keys, return_inverse=True)
    out = torch.zeros(uniq.shape[0], dtype=coef.dtype, device=coef.device)
    out.index_add_(0, inv, coef)
    return uniq, out


def _apply_local(keys: torch.Tensor, coef: torch.Tensor, mat: torch.Tensor, site: int,
                 width: int, tol: float = 1e-15) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a (4^width x 4^width) matrix acting on ``width`` adjacent sites starting at ``site``."""
    shift = 2 * site
    mask = (1 << (2 * width)) - 1
    local = (keys >> shift) & mask
    base = keys & ~(mask << shift)
    new_keys, new_coef = [], []
    for a in range(mat.shape[0]):
        c = mat[a, local] * coef
        keep = c.abs() > tol
        if keep.any():
            new_keys.append(base[keep] | (a << shift))
            new_coef.append(c[keep])
    return _merge(torch.cat(new_keys), torch.cat(new_coef))


def _truncate(keys: torch.Tensor, coef: torch.Tensor, n: int, top_k: int | None,
              max_weight: int | None) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Truncate; returns the discarded fraction of the squared coefficient norm."""
    lost = 0.0
    norm = None
    if max_weight is not None:
        keep = _weights(keys, n) <= max_weight
        if not bool(keep.all()):
            norm = float((coef**2).sum())
            lost += float((coef[~keep] ** 2).sum())
            keys, coef = keys[keep], coef[keep]
    if top_k is not None and coef.shape[0] > top_k:
        norm = float((coef**2).sum()) + lost if norm is None else norm
        idx = torch.topk(coef.abs(), top_k, sorted=False).indices
        mask = torch.ones_like(coef, dtype=torch.bool)
        mask[idx] = False
        lost += float((coef[mask] ** 2).sum())
        keys, coef = keys[idx], coef[idx]
    if norm is None or norm <= 0.0:
        return keys, coef, 0.0
    return keys, coef, lost / norm


def pauli_propagation(model: FloquetModel, string: str, cycles: int, top_k: int | None = None,
                      max_weight: int | None = None, prefer_gpu: bool = True) -> PauliResult:
    """Heisenberg-picture sparse Pauli dynamics with truncation after every gate."""
    import time

    n = model.n
    if n > MAX_QUBITS:
        raise ValueError("packed int64 keys support at most 31 qubits")
    dev = torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    sites = [torch.as_tensor(m, dtype=torch.float64, device=dev) for m in model.single_site_heisenberg()]
    bonds = [torch.as_tensor(m.T, dtype=torch.float64, device=dev) for m in model.zz_maps()]
    r0 = initial_state_vector()
    # <0..0| P |0..0> = 1 if P has only I/Z letters, else 0 (r0 = (1,0,0,1) per site)
    keys = torch.tensor([_pack(pauli_label(string))], dtype=torch.int64, device=dev)
    coef = torch.ones(1, dtype=torch.float64, device=dev)

    def expectation(k: torch.Tensor, c: torch.Tensor) -> float:
        ok = torch.ones_like(c, dtype=torch.bool)
        for i in range(n):
            code = (k >> (2 * i)) & 3
            ok &= (code == 0) | (code == 3)
        return float(c[ok].sum())

    traj = [expectation(keys, coef)]
    discarded, counts = [0.0], [1]
    peak, lost_total = 1, 0.0  # lost_total: sum of per-truncation discarded norm fractions
    for _ in range(cycles):
        for i in range(n):
            keys, coef = _apply_local(keys, coef, sites[i], i, 1)
            keys, coef, lost = _truncate(keys, coef, n, top_k, max_weight)
            lost_total += lost
            peak = max(peak, keys.shape[0])
        for i in range(n - 1):
            keys, coef = _apply_local(keys, coef, bonds[i], i, 2)
            keys, coef, lost = _truncate(keys, coef, n, top_k, max_weight)
            lost_total += lost
            peak = max(peak, keys.shape[0])
        traj.append(expectation(keys, coef))
        discarded.append(lost_total)
        counts.append(int(keys.shape[0]))
    del r0
    return PauliResult(np.array(traj), peak, np.array(discarded), time.perf_counter() - t0,
                       np.array(counts))

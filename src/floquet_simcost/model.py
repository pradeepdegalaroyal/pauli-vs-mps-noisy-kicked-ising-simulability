"""Noisy tilted-field kicked-Ising Floquet model in the Pauli-transfer-matrix (PTM) picture.

All simulators in this package (dense, sparse Pauli, matrix product) share the local maps
built here, so they differ only in how the operator/state vector is *stored*.

Conventions
-----------
* Local Pauli index: 0 = I, 1 = X, 2 = Y, 3 = Z.
* A state is stored by its Pauli expectation vector ``r_a = Tr(P_a rho)``;
  an observable by its coefficient vector ``o_a`` with ``O = sum_a o_a P_a``.
* ``E`` is the Schroedinger-picture one-cycle matrix on ``r``; the Heisenberg picture
  uses ``E^T`` on ``o`` so that ``<O(t)> = o(0) . E^t r(0) = (E^T)^t o(0) . r(0)``.
* One Floquet cycle: ZZ layer, noise, kick layer (Rz then Rx), noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = (I2, PX, PY, PZ)
NOISE_KINDS = ("depolarizing", "dephasing", "amplitude_damping", "none")


def _expm_pauli(theta: float, gen: np.ndarray) -> np.ndarray:
    """exp(-i theta gen / 2) for an involutory generator (gen @ gen = 1)."""
    dim = gen.shape[0]
    return np.cos(theta / 2) * np.eye(dim, dtype=complex) - 1j * np.sin(theta / 2) * gen


def unitary_ptm(u: np.ndarray) -> np.ndarray:
    """PTM R[a, b] = Tr(P_a U P_b U^dagger) / 2^k of a k-qubit unitary (k = 1 or 2)."""
    k = int(np.log2(u.shape[0]))
    labels = [np.eye(1, dtype=complex)]
    for _ in range(k):
        labels = [np.kron(a, b) for a in labels for b in PAULIS]
    d = u.shape[0]
    mat = np.zeros((len(labels), len(labels)))
    for b, pb in enumerate(labels):
        evolved = u @ pb @ u.conj().T
        for a, pa in enumerate(labels):
            mat[a, b] = np.real(np.trace(pa @ evolved)) / d
    return mat


def rx_ptm(theta: float) -> np.ndarray:
    return unitary_ptm(_expm_pauli(theta, PX))


def rz_ptm(theta: float) -> np.ndarray:
    return unitary_ptm(_expm_pauli(theta, PZ))


def zz_ptm(theta: float) -> np.ndarray:
    """16x16 PTM of exp(-i theta Z Z / 2); basis index = 4 * a + b for local codes (a, b)."""
    return unitary_ptm(_expm_pauli(theta, np.kron(PZ, PZ)))


def noise_ptm(kind: str, p: float) -> np.ndarray:
    """Single-qubit noise PTM acting on Pauli expectation vectors (Schroedinger picture)."""
    if kind == "none" or p == 0.0:
        return np.eye(4)
    if kind == "depolarizing":  # rho -> (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z)
        lam = 1.0 - 4.0 * p / 3.0
        return np.diag([1.0, lam, lam, lam])
    if kind == "dephasing":  # phase flip with probability p
        return np.diag([1.0, 1.0 - 2.0 * p, 1.0 - 2.0 * p, 1.0])
    if kind == "amplitude_damping":  # decay towards |0>, gamma = p (non-unital)
        mat = np.diag([1.0, np.sqrt(1.0 - p), np.sqrt(1.0 - p), 1.0 - p])
        mat[3, 0] = p
        return mat
    raise ValueError(f"unknown noise kind {kind!r}")


@dataclass(frozen=True)
class FloquetModel:
    """Disordered tilted-field kicked Ising chain with open boundaries.

    Angles are rotation angles in ``exp(-i theta P / 2)``; ``seed`` draws a multiplicative
    disorder ``1 + width * u`` (u uniform in [-1, 1]) on every angle, so different seeds are
    different (but statistically equivalent) circuits.
    """

    n: int
    theta_j: float = 0.9
    theta_x: float = 0.8
    theta_z: float = 0.5
    width: float = 0.15
    width_j: float | None = None  # disorder width of the ZZ angles (default: same as ``width``)
    p: float = 0.0
    noise: str = "depolarizing"
    seed: int = 0
    j_angles: np.ndarray = field(init=False, repr=False, compare=False)
    x_angles: np.ndarray = field(init=False, repr=False, compare=False)
    z_angles: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(10_000 + self.seed)
        wj = self.width if self.width_j is None else self.width_j
        draw = lambda base, m, w: base * (1.0 + w * rng.uniform(-1, 1, size=m))  # noqa: E731
        object.__setattr__(self, "j_angles", draw(self.theta_j, self.n - 1, wj))
        object.__setattr__(self, "x_angles", draw(self.theta_x, self.n, self.width))
        object.__setattr__(self, "z_angles", draw(self.theta_z, self.n, self.width))

    def with_noise(self, p: float, noise: str | None = None) -> "FloquetModel":
        return FloquetModel(self.n, self.theta_j, self.theta_x, self.theta_z, self.width, self.width_j,
                            p, noise or self.noise, self.seed)

    def window(self, lo: int, hi: int) -> "FloquetModel":
        """Sub-chain of sites lo..hi-1 with the same angles (exact for light-cone-limited runs)."""
        sub = FloquetModel(hi - lo, self.theta_j, self.theta_x, self.theta_z, self.width,
                           self.width_j, self.p, self.noise, self.seed)
        object.__setattr__(sub, "j_angles", self.j_angles[lo:hi - 1].copy())
        object.__setattr__(sub, "x_angles", self.x_angles[lo:hi].copy())
        object.__setattr__(sub, "z_angles", self.z_angles[lo:hi].copy())
        return sub

    # ---- local maps (Schroedinger picture; Heisenberg uses transposes) -------------------
    def zz_maps(self) -> list[np.ndarray]:
        return [zz_ptm(t) for t in self.j_angles]

    def kick_maps(self) -> list[np.ndarray]:
        return [rx_ptm(tx) @ rz_ptm(tz) for tx, tz in zip(self.x_angles, self.z_angles)]

    def noise_map(self) -> np.ndarray:
        return noise_ptm(self.noise, self.p)

    def single_site_schroedinger(self) -> list[np.ndarray]:
        """Per-site map applied after the ZZ layer: N . K_i . N."""
        nm = self.noise_map()
        return [nm @ k @ nm for k in self.kick_maps()]

    def single_site_heisenberg(self) -> list[np.ndarray]:
        """Per-site map applied before the ZZ^T layer in the Heisenberg picture: (N K N)^T."""
        return [m.T for m in self.single_site_schroedinger()]


def initial_state_vector() -> np.ndarray:
    """Local Pauli expectation vector of |0>: (1, 0, 0, 1)."""
    return np.array([1.0, 0.0, 0.0, 1.0])


def pauli_label(string: str) -> list[int]:
    return ["IXYZ".index(c) for c in string]

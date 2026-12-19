"""Experiment plans: lists of chunk configurations for each stage of the study."""

from __future__ import annotations

from .study import Config

THETA_X = (0.15, 0.3, 0.5, 0.75, 1.0)
P_GRID = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08)
SEEDS = (0, 1, 2, 3, 4)


def main_plan() -> list[Config]:
    """Kim-type kicked Ising (Clifford ZZ), 12 qubits: kick angle x noise phase map."""
    return [Config(theta_x=tx, p=p, seed=s, tag="main") for s in SEEDS for tx in THETA_X for p in P_GRID]


def scaling_plan() -> list[Config]:
    """Chain-length scaling at depth 6 (exact light-cone reference beyond 12 qubits)."""
    out = []
    for n in (8, 12, 16, 24):
        for tx in (0.5, 1.0):
            for s in SEEDS:
                out.append(Config(n=n, theta_x=tx, p=0.02, seed=s, cycles=6, tag="scale"))
    return out


def noise_type_plan() -> list[Config]:
    return [Config(theta_x=0.5, p=0.02, noise=k, seed=s, tag="noisetype")
            for k in ("depolarizing", "dephasing", "amplitude_damping") for s in SEEDS]


def tilt_plan() -> list[Config]:
    return [Config(theta_x=0.5, theta_z=tz, p=0.02, seed=s, tag="tilt")
            for tz in (0.0, 0.3, 0.6) for s in SEEDS]


def weight_plan() -> list[Config]:
    return [Config(theta_x=tx, p=p, seed=s, methods=("pauli_weight",), weights=(2, 3, 4, 5, 6), tag="weight")
            for tx in (0.3, 0.75) for p in (0.01, 0.04) for s in SEEDS]


def quick_plan() -> list[Config]:
    """Smoke-test plan (< 1 minute): 6 qubits, two seeds, coarse memory grid."""
    common = dict(n=6, cycles=4, chis=(2, 4, 8), ks=(2**6, 2**8, 2**10), weights=(2, 3))
    out = [Config(theta_x=tx, p=p, seed=s, tag="main", **common)
           for s in (0, 1) for tx in (0.3, 0.9) for p in (0.0, 0.03)]  # 8 chunks
    out += [Config(theta_x=0.5, p=0.02, noise=k, seed=0, tag="noisetype", **common)
            for k in ("depolarizing", "dephasing")]
    out += [Config(theta_x=0.5, theta_z=0.4, p=0.02, seed=0, tag="tilt", **common)]
    out += [Config(theta_x=0.5, p=0.02, seed=0, tag="weight", methods=("pauli_weight",), **common)]
    out += [Config(n=8, theta_x=0.5, p=0.02, seed=0, cycles=3, tag="scale", chis=(2, 4), ks=(2**6, 2**8))]
    return out


STAGES = {"main": main_plan, "scale": scaling_plan, "noisetype": noise_type_plan, "tilt": tilt_plan,
          "weight": weight_plan}

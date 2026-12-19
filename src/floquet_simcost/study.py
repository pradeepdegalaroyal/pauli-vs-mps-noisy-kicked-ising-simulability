"""Resumable experiment chunks: one chunk = one circuit instance, every method and memory level.

A chunk stores the exact reference trajectory and the trajectory, memory and discarded weight
of each truncated run.  Chunks are JSON files named by a hash of their configuration, so a
rerun skips finished chunks and an interrupted run loses at most the chunk in progress.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import dense, mps, pauli
from .model import FloquetModel

DENSE_MAX = 12  # largest chain for a full dense reference
WINDOW_MAX = 13  # largest light-cone window for a windowed exact reference


@dataclass(frozen=True)
class Config:
    """Everything that defines one chunk."""

    n: int = 12
    theta_j: float = float(np.pi / 2)
    width_j: float = 0.0
    theta_x: float = 0.6
    theta_z: float = 0.0
    width: float = 0.15
    p: float = 0.0
    noise: str = "depolarizing"
    seed: int = 0
    cycles: int = 10
    chis: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    ks: tuple[int, ...] = tuple(2**e for e in range(7, 20))
    stop_below: float = 1e-4  # stop raising memory once the max trajectory error is below this
    weights: tuple[int, ...] = ()
    methods: tuple[str, ...] = ("mpo", "mpdo", "pauli_topk")
    tag: str = "main"

    def model(self) -> FloquetModel:
        return FloquetModel(self.n, self.theta_j, self.theta_x, self.theta_z, self.width,
                            self.width_j, self.p, self.noise, self.seed)

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    def string(self) -> str:
        c = self.n // 2
        return "I" * c + "Z" + "I" * (self.n - c - 1)


def reference_trajectory(cfg: Config, prefer_gpu: bool = True) -> tuple[np.ndarray, str]:
    """Exact <Z_c(t)>: full dense chain for n <= 12, else exact light-cone window."""
    model = cfg.model()
    if cfg.n <= DENSE_MAX:
        return dense.heisenberg_trajectory(model, cfg.string(), cfg.cycles, prefer_gpu), "dense"
    radius = cfg.cycles  # light-cone radius grows by one site per cycle
    if 2 * radius + 1 > WINDOW_MAX:
        raise ValueError("no exact reference available for this (n, cycles)")
    c = cfg.n // 2
    sub = model.window(c - radius, c + radius + 1)
    s = "I" * radius + "Z" + "I" * radius
    return dense.heisenberg_trajectory(sub, s, cfg.cycles, prefer_gpu), "light-cone"


def run_chunk(cfg: Config, out_dir: Path, prefer_gpu: bool = True, force: bool = False) -> Path:
    """Run (or skip if present) one chunk and return its JSON path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg.tag}_{cfg.key()}.json"
    if path.exists() and not force:
        return path
    t0 = time.perf_counter()
    model, string = cfg.model(), cfg.string()
    ref, ref_kind = reference_trajectory(cfg, prefer_gpu)
    runs: list[dict] = []

    def sweep(method: str, params, fn) -> None:
        """Run increasing memory levels; stop once the error is negligible (larger = better)."""
        for param in params:
            res = fn(param)
            runs.append({"method": method, "param": int(param), "memory": int(res.memory_words),
                         "traj": [float(x) for x in res.traj],
                         "discarded": [float(x) for x in res.discarded],
                         "seconds": float(res.seconds)})
            if float(np.abs(res.traj - ref).max()) <= cfg.stop_below:
                break

    if "mpo" in cfg.methods:
        sweep("mpo", cfg.chis, lambda c: mps.mps_dynamics(model, string, cfg.cycles, c, "heisenberg"))
    if "mpdo" in cfg.methods:
        sweep("mpdo", cfg.chis, lambda c: mps.mps_dynamics(model, string, cfg.cycles, c, "schroedinger"))
    if "pauli_topk" in cfg.methods:
        sweep("pauli_topk", cfg.ks, lambda k: pauli.pauli_propagation(
            model, string, cfg.cycles, top_k=k, prefer_gpu=prefer_gpu))
    if "pauli_weight" in cfg.methods:
        sweep("pauli_weight", cfg.weights, lambda w: pauli.pauli_propagation(
            model, string, cfg.cycles, max_weight=w, prefer_gpu=prefer_gpu))
    payload = {"config": asdict(cfg), "reference": [float(x) for x in ref], "reference_kind": ref_kind,
               "runs": runs, "seconds": time.perf_counter() - t0}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, default=list))
    tmp.replace(path)
    return path


def load_chunks(res_dir: Path, tag: str | None = None) -> list[dict]:
    out = []
    for f in sorted(res_dir.glob(f"{tag or ''}*.json")):
        out.append(json.loads(f.read_text()))
    return out


def chunk_errors(chunk: dict) -> list[dict]:
    """Flatten a chunk to one record per (run, cycle t >= 1) with absolute error."""
    cfg, ref = chunk["config"], np.array(chunk["reference"])
    rows = []
    for r in chunk["runs"]:
        traj, disc = np.array(r["traj"]), np.array(r["discarded"])
        err = np.abs(traj - ref)
        for t in range(1, len(ref)):
            rows.append({**{k: cfg[k] for k in ("tag", "n", "theta_j", "theta_x", "theta_z", "p",
                                                "noise", "seed")},
                         "method": r["method"], "param": r["param"], "memory": r["memory"],
                         "t": t, "err": float(err[t]), "ref": float(ref[t]),
                         "discarded": float(disc[t]), "seconds": r["seconds"]})
    return rows


def memory_to_target(memory: np.ndarray, err: np.ndarray, tol: float) -> float:
    """Smallest stored-word count whose error is <= tol (inf if the grid never reaches it).

    Errors are made monotone (running minimum over increasing memory) so a lucky cancellation
    at small memory is not counted unless larger memory also stays below tol.
    """
    order = np.argsort(memory)
    mem, e = np.asarray(memory)[order], np.asarray(err)[order]
    # require that the error stays below tol for all larger memories on the grid
    for i in range(len(mem)):
        if np.all(e[i:] <= tol):
            return float(mem[i])
    return float("inf")

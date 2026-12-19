"""Exact noisy and noise-amplified trajectories feeding the zero-noise-extrapolation baseline."""

from __future__ import annotations

import json
from pathlib import Path

from . import dense
from .study import Config, load_chunks

SCALES = (1.0, 1.5, 2.0)  # noise-amplification factors lambda (physical error rate x lambda)


def run(res_dir: Path, quick: bool = False, prefer_gpu: bool = True, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    """For each main-grid cell with p > 0 store exact <Z_c(t)> at p*lambda and at p = 0."""
    out_dir = res_dir / "zne"
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(res_dir / "chunks", "main")
    ideal = {(c["config"]["theta_x"], c["config"]["seed"]): c["reference"]
             for c in chunks if c["config"]["p"] == 0.0}
    for ch in chunks:
        cfg_d = ch["config"]
        if cfg_d["p"] == 0.0 or (not quick and cfg_d["seed"] not in seeds):
            continue
        path = out_dir / f"zne_{ch['config']['tag']}_{Config(**_cfg(cfg_d)).key()}.json"
        if path.exists():
            continue
        cfg = Config(**_cfg(cfg_d))
        model, s = cfg.model(), cfg.string()
        trajs = {"1.0": ch["reference"]}
        for lam in SCALES[1:]:
            trajs[str(lam)] = [float(x) for x in dense.heisenberg_trajectory(
                model.with_noise(cfg.p * lam), s, cfg.cycles, prefer_gpu)]
        key = (cfg_d["theta_x"], cfg_d["seed"])
        trajs["0.0"] = ideal.get(key) or [float(x) for x in dense.heisenberg_trajectory(
            model.with_noise(0.0), s, cfg.cycles, prefer_gpu)]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"config": cfg_d, "scales": list(SCALES), "traj": trajs}))
        tmp.replace(path)


def _cfg(d: dict) -> dict:
    out = dict(d)
    for k in ("chis", "ks", "weights", "methods"):
        out[k] = tuple(out[k])
    return out

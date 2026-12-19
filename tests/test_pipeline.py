"""Tiny end-to-end checks of the chunk runner and the analysis layer."""

import json

import numpy as np
import pandas as pd

from floquet_simcost.analysis import CAP, log_ratio_map, mstar_table
from floquet_simcost.headline import indicator_accuracy
from floquet_simcost.study import Config, run_chunk

TINY = dict(n=6, cycles=3, chis=(2, 4, 16), ks=(2**5, 2**8, 2**11), weights=(2, 3))


def test_chunk_is_resumable_and_consistent(tmp_path):
    cfg = Config(theta_x=0.6, p=0.02, seed=0, tag="main", **TINY)
    path = run_chunk(cfg, tmp_path, prefer_gpu=False)
    stamp = path.stat().st_mtime_ns
    assert run_chunk(cfg, tmp_path, prefer_gpu=False) == path
    assert path.stat().st_mtime_ns == stamp  # finished chunk is skipped, not recomputed
    data = json.loads(path.read_text())
    assert data["reference_kind"] == "dense"
    assert {r["method"] for r in data["runs"]} == {"mpo", "mpdo", "pauli_topk"}
    big = max((r for r in data["runs"] if r["method"] == "mpo"), key=lambda r: r["memory"])
    assert np.abs(np.array(big["traj"]) - np.array(data["reference"])).max() < 1e-8


def test_mstar_and_phase_map(tmp_path):
    for tx in (0.3, 0.9):
        for p in (0.0, 0.05):
            run_chunk(Config(theta_x=tx, p=p, seed=0, tag="main", **TINY), tmp_path, prefer_gpu=False)
    df = mstar_table(tmp_path, "main")
    assert set(df.method) == {"mpo", "mpdo", "pauli_topk"}
    assert (df.mstar[np.isfinite(df.mstar)] <= CAP).all()
    lm = log_ratio_map(df, "mpo", "pauli_topk", 3, "S1e3")
    assert len(lm) == 4 and {"lr", "trivial"} <= set(lm.columns)


def test_indicator_accuracy_perfect_indicator():
    rows = []
    for seed in range(3):
        for m, mem, err, disc in [("mpo", 1e3, 0.1, 0.5), ("pauli_topk", 1e3, 0.2, 0.9),
                                  ("mpo", 1e4, 0.2, 0.7), ("pauli_topk", 1e4, 0.01, 0.1)]:
            rows.append({"theta_x": 0.5, "p": 0.01, "seed": seed, "method": m, "memory": mem,
                         "err": err, "disc": disc})
    acc = indicator_accuracy(pd.DataFrame(rows), "mpo")
    assert acc["accuracy"] == 1.0 and acc["pairs"] == 15

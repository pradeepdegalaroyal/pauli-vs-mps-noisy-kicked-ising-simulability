"""Aggregate chunk files into memory-to-target tables used by the figures and the README."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .study import load_chunks, memory_to_target

TOLS = {"S1e3": 1 / np.sqrt(1e3), "S1e4": 1 / np.sqrt(1e4), "S1e5": 1 / np.sqrt(1e5)}
CAP = 4.0e6  # censoring value (words) for targets the memory grid never reaches
FLOOR = 256.0  # smallest memory (words) that every method's grid can resolve: Pauli Top-K, K = 128
METHODS = ("mpo", "mpdo", "pauli_topk", "pauli_weight")


def mstar_table(res_dir: Path, tag: str) -> pd.DataFrame:
    """One row per (chunk, method, depth T, tolerance): memory words needed to reach the target.

    The error of depth T is the maximum absolute error over cycles 1..T, so the target holds for
    the whole time series up to T.  ``mstar`` is ``inf`` when the memory grid does not reach it.
    """
    rows = []
    for ch in load_chunks(res_dir, tag):
        cfg, ref = ch["config"], np.array(ch["reference"])
        for method in METHODS:
            runs = [r for r in ch["runs"] if r["method"] == method]
            if not runs:
                continue
            mem = np.array([r["memory"] for r in runs], float)
            errs = np.array([np.maximum.accumulate(np.abs(np.array(r["traj"]) - ref)[1:]) for r in runs])
            for t in range(1, len(ref)):
                trivial = float(np.abs(ref[1:t + 1]).max())
                for name, tol in TOLS.items():
                    rows.append({
                        "tag": cfg["tag"], "n": cfg["n"], "theta_x": cfg["theta_x"],
                        "theta_z": cfg["theta_z"], "p": cfg["p"], "noise": cfg["noise"],
                        "seed": cfg["seed"], "method": method, "T": t, "tol_name": name, "tol": tol,
                        "mstar": memory_to_target(mem, errs[:, t - 1], tol),
                        "trivial": trivial <= tol, "signal": trivial,
                    })
    return pd.DataFrame(rows)


def capped(series: pd.Series) -> pd.Series:
    """Censor unreachable targets at CAP and raise values below the common grid floor to FLOOR."""
    return series.replace(np.inf, CAP).clip(lower=FLOOR, upper=CAP)


def log_ratio_map(df: pd.DataFrame, num: str, den: str, T: int, tol_name: str,
                  tag: str = "main") -> pd.DataFrame:
    """Mean over seeds of log10(M*_num / M*_den) per (theta_x, p); NaN where the cell is trivial."""
    d = df[(df.tag == tag) & (df["T"] == T) & (df.tol_name == tol_name) & df.method.isin([num, den])]
    d = d.assign(m=capped(d.mstar))
    piv = d.pivot_table(index=["theta_x", "p", "seed"], columns="method", values="m").reset_index()
    triv = d.groupby(["theta_x", "p", "seed"]).trivial.first().reset_index()
    piv = piv.merge(triv, on=["theta_x", "p", "seed"])
    piv["lr"] = np.log10(piv[num] / piv[den])
    piv.loc[piv.trivial, "lr"] = np.nan
    piv.loc[(piv[num] >= CAP) & (piv[den] >= CAP), "lr"] = np.nan  # neither reaches the target
    out = piv.groupby(["theta_x", "p"]).agg(lr=("lr", "mean"), lr_std=("lr", "std"),
                                            trivial=("trivial", "mean"),
                                            censored=(num, lambda s: float((s >= CAP).mean()))).reset_index()
    return out

"""Headline numbers quoted in the README (all derived from the tables in results/)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import CAP, capped, log_ratio_map


def compute_headline(df: pd.DataFrame, er: pd.DataFrame, zt: pd.DataFrame, T: int) -> dict:
    out: dict = {"depth": T}
    main = df[(df.tag == "main") & (df["T"] == T) & (df.tol_name == "S1e4")].copy()
    main["m"] = capped(main.mstar)
    for den in ("mpo", "mpdo"):
        lm = log_ratio_map(df, den, "pauli_topk", T, "S1e4")
        if lm.empty:
            continue
        valid = lm.dropna(subset=["lr"])
        out[f"{den}_vs_pauli_cells_total"] = int(len(lm))
        out[f"{den}_vs_pauli_cells_nontrivial"] = int(len(valid))
        out[f"{den}_vs_pauli_cells_pauli_wins"] = int((valid.lr > 0).sum())
        out[f"{den}_vs_pauli_max_log10_ratio"] = float(valid.lr.max()) if len(valid) else None
        out[f"{den}_vs_pauli_min_log10_ratio"] = float(valid.lr.min()) if len(valid) else None
        wins = valid[valid.lr > 0].sort_values("lr", ascending=False)
        out[f"{den}_vs_pauli_best_cell"] = (wins.iloc[0][["theta_x", "p", "lr"]].to_dict() if len(wins) else None)
        out[f"{den}_vs_pauli_pauli_win_cells"] = wins[["theta_x", "p", "lr"]].to_dict("records")
        cross = {}
        for tx, g in lm.sort_values("p").groupby("theta_x"):
            ok = (g.lr > 0).values
            first = None
            for i in range(len(ok)):
                if ok[i:].all():
                    first = float(g.p.values[i])
                    break
            cross[str(tx)] = first  # smallest p from which Pauli Top-K needs less memory for all larger p
        out[f"{den}_vs_pauli_crossover_p_by_theta_x"] = cross
        # seed-level win fraction (non-trivial, both resolved)
        d = main[main.method.isin([den, "pauli_topk"])]
        piv = d.pivot_table(index=["theta_x", "p", "seed"], columns="method", values="m").reset_index()
        triv = d.groupby(["theta_x", "p", "seed"]).trivial.first().reset_index()
        piv = piv.merge(triv, on=["theta_x", "p", "seed"])
        piv = piv[~piv.trivial & ~((piv[den] >= CAP) & (piv["pauli_topk"] >= CAP))]
        out[f"{den}_vs_pauli_seedlevel_pauli_win_fraction"] = float((piv["pauli_topk"] < piv[den]).mean()) if len(piv) else None
        out[f"{den}_vs_pauli_seedlevel_n"] = int(len(piv))
    # median memory per method across non-trivial cells
    for m in ("mpo", "mpdo", "pauli_topk"):
        dm = main[(main.method == m) & ~main.trivial]
        out[f"median_mstar_{m}"] = float(dm.m.median()) if len(dm) else None
        out[f"censored_fraction_{m}"] = float((dm.m >= CAP).mean()) if len(dm) else None
    out["indicator_vs_mpo"] = indicator_accuracy(er, "mpo")
    out["indicator_vs_mpdo"] = indicator_accuracy(er, "mpdo")
    if not zt.empty:
        z = zt[(zt.shots == 1e4)]
        out["zne_rmse_by_p_theta0.5_shots1e4"] = z[z.theta_x == 0.5].groupby("p").zne_rmse.mean().to_dict()
        out["raw_bias_by_p_theta0.5"] = z[z.theta_x == 0.5].groupby("p").raw_bias.apply(lambda s: float(s.abs().mean())).to_dict()
    return out


BUDGETS = (3e3, 1e4, 3e4, 1e5, 3e5)


def indicator_accuracy(er: pd.DataFrame, rival: str = "mpo", floor: float = 1e-4) -> dict:
    """Does the smaller accumulated discarded norm pick the smaller true error at equal memory?

    For every circuit instance and memory budget the largest run of each method that fits the budget
    is taken; pairs where both errors are below ``floor`` (a tie) are skipped.
    """
    hits, total = 0, 0
    by_budget: dict[float, list[int]] = {b: [0, 0] for b in BUDGETS}
    for _, g in er.groupby(["theta_x", "p", "seed"]):
        for b in BUDGETS:
            pick = {}
            for m in (rival, "pauli_topk"):
                gm = g[(g.method == m) & (g.memory <= b)]
                if len(gm):
                    pick[m] = gm.sort_values("memory").iloc[-1]
            if len(pick) < 2:
                continue
            a, c = pick[rival], pick["pauli_topk"]
            if a.err < floor and c.err < floor:
                continue
            if a.err == c.err or a.disc == c.disc:
                continue
            total += 1
            by_budget[b][1] += 1
            ok = (a.disc < c.disc) == (a.err < c.err)
            hits += int(ok)
            by_budget[b][0] += int(ok)
    return {"rival": rival, "pairs": total, "accuracy": (hits / total) if total else None,
            "by_budget": {str(int(b)): (v[0] / v[1] if v[1] else None) for b, v in by_budget.items()}}

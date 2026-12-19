"""Tables, headline numbers and figures built only from files in ``results/``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import zne  # noqa: E402
from .analysis import CAP, TOLS, capped, log_ratio_map, mstar_table  # noqa: E402
from .study import load_chunks  # noqa: E402

# Okabe-Ito colour-blind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
STYLE = {  # method -> (label, colour, linestyle, marker, hatch)
    "mpo": ("Heisenberg MPO", OI["blue"], "-", "o", "//"),
    "mpdo": ("Schroedinger MPDO", OI["green"], "--", "s", "\\\\"),
    "pauli_topk": ("Pauli Top-K", OI["verm"], "-.", "^", "xx"),
    "pauli_weight": ("Pauli weight cut", OI["purple"], ":", "D", ".."),
}
DIV = LinearSegmentedColormap.from_list("oi_div", [OI["verm"], "#FFFFFF", OI["blue"]])
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 100, "savefig.dpi": 200,
                     "axes.grid": True, "grid.alpha": 0.25})
T_MAIN = 10


def _save(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _err_records(res_dir: Path, tag: str, T: int) -> pd.DataFrame:
    """One row per (chunk, method, param): memory and max error over cycles 1..T."""
    rows = []
    for ch in load_chunks(res_dir / "chunks", tag):
        cfg, ref = ch["config"], np.array(ch["reference"])
        Tt = min(T, len(ref) - 1)
        for r in ch["runs"]:
            tr, dc = np.array(r["traj"]), np.array(r["discarded"])
            rows.append({"n": cfg["n"], "theta_x": cfg["theta_x"], "theta_z": cfg["theta_z"], "p": cfg["p"],
                         "noise": cfg["noise"], "seed": cfg["seed"], "method": r["method"],
                         "param": r["param"], "memory": r["memory"], "seconds": r["seconds"],
                         "err": float(np.abs(tr - ref)[1:Tt + 1].max()), "disc": float(dc[Tt]),
                         "signal": float(np.abs(ref[1:Tt + 1]).max())})
    return pd.DataFrame(rows)


def _band(ax, x, ys: pd.DataFrame, **kw) -> None:
    m, s = ys.mean(), ys.std().fillna(0.0)
    ax.plot(x, m, **kw)
    ax.fill_between(x, np.maximum(m - s, 1e-3 * m), m + s, color=kw.get("color"), alpha=0.18, lw=0)


# --------------------------------------------------------------------------------------
def fig_phase_map(df: pd.DataFrame, fig_dir: Path, T: int, summary_rows: list) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, den, title in zip(axes, ("mpo", "mpdo"), ("(a) Pauli Top-K vs Heisenberg MPO",
                                                      "(b) Pauli Top-K vs Schroedinger MPDO")):
        lm = log_ratio_map(df, den, "pauli_topk", T, "S1e4")
        if lm.empty:
            continue
        piv = lm.pivot(index="theta_x", columns="p", values="lr")
        xs, ys = piv.columns.values, piv.index.values
        z = piv.values
        zz = np.nan_to_num(z, nan=0.0)
        cs = ax.contourf(xs, ys, zz, levels=np.linspace(-2, 2, 17), cmap=DIV, extend="both")
        if (z > 0).any() and (z < 0).any():
            ax.contour(xs, ys, zz, levels=[0.0], colors="k", linewidths=2.0)
        mask = np.isnan(z)
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                if mask[iy, ix]:
                    ax.plot(x, y, marker="s", ms=10, mfc="#DDDDDD", mec="k", mew=0.6, ls="none", zorder=5)
        ax.scatter(np.tile(xs, len(ys)), np.repeat(ys, len(xs)), s=6, c="k", zorder=6)
        ax.set_xlabel("depolarising probability per qubit per layer, p")
        ax.set_title(title)
        for _, r in lm.iterrows():
            summary_rows.append({"comparison": f"{den}_over_pauli_topk", "theta_x": r.theta_x, "p": r.p,
                                 "mean_log10_ratio": r.lr, "std_log10_ratio": r.lr_std,
                                 "trivial_fraction": r.trivial, "pauli_censored_fraction": r.censored})
    axes[0].set_ylabel("kick angle theta_x (rad)")
    cb = fig.colorbar(cs, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("log10 (memory of MPS-type method / memory of Pauli Top-K)\n> 0: Pauli Top-K needs less memory")
    fig.suptitle(f"Where Pauli propagation beats matrix products: 12 qubits, depth {T}, target error 0.01 "
                 "(grey squares: trivial or unresolved cell)", fontsize=10, y=1.02)
    _save(fig, fig_dir, "fig1_phase_map.png")


def fig_error_vs_memory(er: pd.DataFrame, fig_dir: Path, cells: list[tuple[float, float]]) -> None:
    fig, axes = plt.subplots(1, len(cells), figsize=(3.7 * len(cells), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (tx, p) in zip(axes, cells):
        d = er[(er.theta_x == tx) & (er.p == p)]
        for m in ("mpo", "mpdo", "pauli_topk"):
            dm = d[d.method == m]
            if dm.empty:
                continue
            g = dm.groupby("param")
            lab, col, ls, mk, _ = STYLE[m]
            x = g.memory.mean().values
            _band(ax, x, g.err, color=col, ls=ls, marker=mk, ms=4, label=lab)
        ax.axhline(0.01, color="k", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("stored words (peak)")
        ax.set_title(f"theta_x = {tx}, p = {p}")
    axes[0].set_ylabel("max error of <Z_c(t)>, t <= 10")
    axes[0].legend(fontsize=7)
    fig.suptitle("Error against memory at equal storage (mean +/- std over 5 seeds; dotted: target 0.01)", fontsize=10)
    _save(fig, fig_dir, "fig2_error_vs_memory.png")


def fig_depth_and_noise(df: pd.DataFrame, fig_dir: Path) -> None:
    d = df[(df.tag == "main") & (df.tol_name == "S1e4")]
    d = d.assign(m=capped(d.mstar))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
    for ax, (tx, p) in zip(axes[:2], [(0.3, 0.02), (0.75, 0.02)]):
        dd = d[(d.theta_x == tx) & (d.p == p)]
        for m in ("mpo", "mpdo", "pauli_topk"):
            dm = dd[dd.method == m]
            if dm.empty:
                continue
            lab, col, ls, mk, _ = STYLE[m]
            g = dm.groupby("T").m
            _band(ax, np.array(sorted(dm["T"].unique())), g, color=col, ls=ls, marker=mk, ms=4, label=lab)
        ax.set_xlabel("depth T (Floquet cycles)"); ax.set_yscale("log")
        ax.set_title(f"theta_x = {tx}, p = {p}")
    ax = axes[2]
    dd = d[(d.theta_x == 0.5) & (d["T"] == T_MAIN)]
    for m in ("mpo", "mpdo", "pauli_topk"):
        dm = dd[dd.method == m]
        if dm.empty:
            continue
        lab, col, ls, mk, _ = STYLE[m]
        ps = np.array(sorted(dm.p.unique()))
        _band(ax, ps, dm.groupby("p").m, color=col, ls=ls, marker=mk, ms=4, label=lab)
    ax.set_xlabel("depolarising probability p"); ax.set_yscale("log")
    ax.set_title(f"theta_x = 0.5, T = {T_MAIN}")
    axes[0].set_ylabel("memory to reach error 0.01 (words)")
    axes[0].legend(fontsize=7)
    for a in axes:
        a.axhline(CAP, color="gray", lw=0.8, ls=":")
    fig.suptitle("Memory cost against depth and noise (mean +/- std over seeds; dotted: censoring level)", fontsize=10)
    _save(fig, fig_dir, "fig3_depth_noise.png")


def _grouped_bars(ax, groups: list, labels: list[str], series: dict[str, list[tuple[float, float]]], title: str) -> None:
    w = 0.8 / len(series)
    for k, (m, vals) in enumerate(series.items()):
        lab, col, _, _, hatch = STYLE[m]
        x = np.arange(len(groups)) + k * w - 0.4 + w / 2
        ax.bar(x, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=col, alpha=0.75,
               edgecolor="k", hatch=hatch, label=lab, capsize=2)
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(labels)
    ax.set_yscale("log"); ax.set_title(title)


def fig_ablation_bars(df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    d = df[(df.tol_name == "S1e4") & (df["T"] == T_MAIN)]
    d = d.assign(m=capped(d.mstar))
    for ax, (tag, col, groups, labels, title) in zip(axes, [
        ("noisetype", "noise", ["depolarizing", "dephasing", "amplitude_damping"],
         ["depolarising", "dephasing", "amplitude\ndamping"], "(a) noise channel (p = 0.02, theta_x = 0.5)"),
        ("tilt", "theta_z", [0.0, 0.3, 0.6], ["0 (integrable)", "0.3", "0.6"],
         "(b) longitudinal kick theta_z (p = 0.02, theta_x = 0.5)")]):
        dd = d[d.tag == tag]
        if dd.empty:
            continue
        series = {}
        for m in ("mpo", "mpdo", "pauli_topk"):
            vals = []
            for g in groups:
                s = dd[(dd.method == m) & (dd[col] == g)].m
                vals.append((float(s.mean()), float(s.std()) if len(s) > 1 else 0.0))
            series[m] = vals
        _grouped_bars(ax, groups, labels, series, title)
        ax.axhline(CAP, color="gray", lw=0.8, ls=":")
    axes[0].set_ylabel("memory to reach error 0.01 (words)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Ablations at depth 10 (mean +/- std over 5 seeds; dotted: censoring level)", fontsize=10)
    _save(fig, fig_dir, "fig4_ablation_bars.png")


def fig_weight_vs_topk(er_main: pd.DataFrame, er_w: pd.DataFrame, fig_dir: Path, cells: list) -> None:
    fig, axes = plt.subplots(1, len(cells), figsize=(3.7 * len(cells), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (tx, p) in zip(axes, cells):
        for m, d in (("pauli_topk", er_main), ("pauli_weight", er_w), ("mpo", er_main)):
            dm = d[(d.theta_x == tx) & (d.p == p) & (d.method == m)]
            if dm.empty:
                continue
            lab, col, ls, mk, _ = STYLE[m]
            g = dm.groupby("param")
            _band(ax, g.memory.mean().values, g.err, color=col, ls=ls, marker=mk, ms=4, label=lab)
        ax.axhline(0.01, color="k", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("stored words (peak)")
        ax.set_title(f"theta_x = {tx}, p = {p}")
    axes[0].set_ylabel("max error of <Z_c(t)>, t <= 10"); axes[0].legend(fontsize=7)
    fig.suptitle("Ablation: coefficient-ranked (Top-K) versus weight-cutoff Pauli truncation", fontsize=10)
    _save(fig, fig_dir, "fig5_weight_vs_topk.png")


def fig_scaling_n(df: pd.DataFrame, fig_dir: Path) -> None:
    d = df[(df.tag == "scale") & (df.tol_name == "S1e4") & (df["T"] == 6)]
    d = d.assign(m=capped(d.mstar))
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, tx in zip(axes, (0.5, 1.0)):
        for m in ("mpo", "mpdo", "pauli_topk"):
            dm = d[(d.theta_x == tx) & (d.method == m)]
            if dm.empty:
                continue
            lab, col, ls, mk, _ = STYLE[m]
            _band(ax, np.array(sorted(dm.n.unique())), dm.groupby("n").m, color=col, ls=ls, marker=mk, ms=4, label=lab)
        ax.set_xlabel("number of qubits n"); ax.set_yscale("log"); ax.set_title(f"theta_x = {tx}, p = 0.02, T = 6")
    axes[0].set_ylabel("memory to reach error 0.01 (words)"); axes[0].legend(fontsize=7)
    fig.suptitle("System-size scaling (exact light-cone reference for n > 12)", fontsize=10)
    _save(fig, fig_dir, "fig6_scaling_n.png")


def zne_table(res_dir: Path, T: int = T_MAIN) -> pd.DataFrame:
    """Exact bias and shot-noise error of the ZNE-mitigated emulated device per cell."""
    rows = []
    for f in sorted((res_dir / "zne").glob("zne_*.json")):
        d = json.loads(f.read_text())
        cfg, sc = d["config"], np.array(d["scales"])
        t = min(T, len(d["traj"]["0.0"]) - 1)
        noisy = np.array([d["traj"][str(s)][t] for s in sc])
        ideal = d["traj"]["0.0"][t]
        for shots in (1e3, 1e4, 1e5):
            rmse, bias, std = zne.zne_rmse(noisy, ideal, sc, int(shots))
            rows.append({"theta_x": cfg["theta_x"], "p": cfg["p"], "seed": cfg["seed"], "shots": int(shots),
                         "zne_rmse": rmse, "zne_bias": bias, "zne_std": std,
                         "raw_bias": float(noisy[0] - ideal), "shot_floor": zne.shot_error(float(noisy[0]), int(shots)),
                         "ideal": float(ideal)})
    return pd.DataFrame(rows)


def fig_zne(zt: pd.DataFrame, er_main: pd.DataFrame, fig_dir: Path) -> None:
    if zt.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    ax = axes[0]
    for shots, col, mk in ((1e4, OI["blue"], "o"), (1e5, OI["green"], "s")):
        d = zt[(zt.theta_x == 0.5) & (zt.shots == shots)]
        if d.empty:
            continue
        g = d.groupby("p").zne_rmse
        _band(ax, np.array(sorted(d.p.unique())), g, color=col, marker=mk, ls="-", ms=4, label=f"ZNE device, {int(shots):.0e} shots/level")
    # classical error on the *ideal* circuit (p = 0) at fixed memory
    base = er_main[(er_main.theta_x == 0.5) & (er_main.p == 0.0)]
    for m, budget, ls in (("mpdo", 1e5, "--"), ("pauli_topk", 1e5, "-.")):
        dm = base[base.method == m]
        if dm.empty:
            continue
        pick = dm.groupby("param").agg(memory=("memory", "mean"), err=("err", "mean"))
        pick = pick[pick.memory <= budget]
        if len(pick):
            ax.axhline(pick.err.iloc[-1], color=STYLE[m][1], ls=ls, label=f"{STYLE[m][0]} on ideal circuit, <= {budget:.0e} words")
    ax.set_yscale("log"); ax.set_xlabel("physical depolarising probability p"); ax.set_ylabel("error of the zero-noise estimate")
    ax.set_title("(a) mitigated device vs classical ideal-circuit simulation")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    ax = axes[1]
    d = zt[(zt.theta_x == 0.5) & (zt.p == 0.02)]
    if not d.empty:
        w = 0.25
        for k, (col, key, lab, h) in enumerate([(OI["verm"], "raw_bias", "raw noisy bias", "xx"),
                                                (OI["blue"], "zne_bias", "ZNE bias", "//"),
                                                (OI["green"], "zne_std", "ZNE shot std", "..")]):
            vals = d[d.shots == 1e4]
            ax.bar(k * w, vals[key].abs().mean(), w, yerr=vals[key].abs().std() if len(vals) > 1 else 0, color=col,
                   edgecolor="k", hatch=h, alpha=0.75, label=lab, capsize=2)
        ax.set_xticks([]); ax.set_ylabel("absolute error contribution")
        ax.set_title("(b) error budget at p = 0.02, 1e4 shots/level"); ax.legend(fontsize=7)
    fig.suptitle("Quantum baseline: zero-noise extrapolation (scales 1, 1.5, 2; Richardson) at depth 10, theta_x = 0.5",
                 fontsize=10, y=1.02)
    _save(fig, fig_dir, "fig7_zne_baseline.png")


def fig_indicator(er: pd.DataFrame, fig_dir: Path, rows: list) -> dict:
    d = er[(er.method.isin(["mpo", "mpdo", "pauli_topk"])) & (er.err > 1e-6) & (er.disc > 0)]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    out = {}
    for m in ("mpo", "mpdo", "pauli_topk"):
        dm = d[d.method == m]
        if dm.empty:
            continue
        lab, col, _, mk, _ = STYLE[m]
        ax.scatter(dm.disc, dm.err, s=6, alpha=0.35, color=col, marker=mk, label=lab)
        out[m] = float(dm[["disc", "err"]].rank().corr().iloc[0, 1])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("accumulated discarded norm fraction (a-posteriori indicator)")
    ax.set_ylabel("true max error of <Z_c(t)>")
    ax.set_title("Truncation indicator versus true error"); ax.legend(fontsize=7, markerscale=2)
    _save(fig, fig_dir, "fig8_indicator.png")
    return out


# --------------------------------------------------------------------------------------
def make_all(res_dir: Path, fig_dir: Path, quick: bool = False) -> None:
    res_dir.mkdir(parents=True, exist_ok=True)
    tags = [t for t in ("main", "scale", "noisetype", "tilt", "weight") if load_chunks(res_dir / "chunks", t)]
    frames = [mstar_table(res_dir / "chunks", t) for t in tags]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(res_dir / "memory_to_target.csv", index=False)
    T = 4 if quick else T_MAIN
    summary: list = []
    er_main = _err_records(res_dir, "main", T)
    er_main.to_csv(res_dir / "error_vs_memory_main.csv", index=False)
    fig_phase_map(df, fig_dir, T, summary)
    if not quick:
        fig_error_vs_memory(er_main, fig_dir, [(0.3, 0.02), (0.75, 0.02), (0.75, 0.0)])
        fig_depth_and_noise(df, fig_dir)
    else:
        fig_error_vs_memory(er_main, fig_dir, [(0.3, 0.03), (0.9, 0.03)])
    if "noisetype" in tags and "tilt" in tags:
        fig_ablation_bars(df, fig_dir)
    if "weight" in tags:
        er_w = _err_records(res_dir, "weight", T)
        er_w.to_csv(res_dir / "error_vs_memory_weight.csv", index=False)
        cells = [(0.3, 0.01), (0.3, 0.04), (0.75, 0.01), (0.75, 0.04)] if not quick else [(0.5, 0.02)]
        fig_weight_vs_topk(er_main if not quick else _err_records(res_dir, "weight", T), er_w, fig_dir, cells)
    if "scale" in tags:
        fig_scaling_n(df, fig_dir)
    if "weight" in tags:
        d = df[(df["T"] == T) & (df.tol_name.isin(["S1e3", "S1e4"])) & df.method.isin(["pauli_weight", "pauli_topk"])
               & df.theta_x.isin([0.3, 0.75]) & df.p.isin([0.01, 0.04]) & (df.tag.isin(["weight", "main"]))
               & (df.theta_z == 0.0) & (df.noise == "depolarizing")]
        d = d.assign(m=capped(d.mstar), censored=np.isinf(d.mstar))
        d.groupby(["theta_x", "p", "tol_name", "method"]).agg(
            mean_mstar=("m", "mean"), std_mstar=("m", "std"), censored_fraction=("censored", "mean")
        ).reset_index().to_csv(res_dir / "weight_ablation.csv", index=False)
    zt = zne_table(res_dir)
    if not zt.empty:
        zt.to_csv(res_dir / "zne_baseline.csv", index=False)
        fig_zne(zt, er_main, fig_dir)
    ind = fig_indicator(er_main, fig_dir, summary)
    pd.DataFrame(summary).to_csv(res_dir / "phase_summary.csv", index=False)
    (res_dir / "indicator_rank_correlation.json").write_text(json.dumps(ind, indent=1))
    from .headline import compute_headline
    (res_dir / "headline.json").write_text(json.dumps(compute_headline(df, er_main, zt, T), indent=1, default=float))

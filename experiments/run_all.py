"""Reproduce the whole study.

    python experiments/run_all.py            # full study (several hours; resumable)
    python experiments/run_all.py --quick    # < 1 minute smoke run in a temporary directory
    python experiments/run_all.py --stage sim --budget-min 9   # run chunks for at most 9 minutes
    python experiments/run_all.py --stage analyze              # rebuild tables and figures only

Finished chunks are stored as JSON in ``results/chunks`` and skipped on a rerun.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

torch.set_num_threads(6)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.6)  # stay below ~5 GB of the 8 GB card

from floquet_simcost import plan  # noqa: E402
from floquet_simcost.study import run_chunk  # noqa: E402


def simulate(chunks_dir: Path, configs, budget_s: float, prefer_gpu: bool) -> tuple[int, int]:
    """Run unfinished chunks until the time budget is used; return (done, remaining)."""
    t0, done = time.perf_counter(), 0
    todo = [c for c in configs if not (chunks_dir / f"{c.tag}_{c.key()}.json").exists()]
    for i, cfg in enumerate(todo):
        if time.perf_counter() - t0 > budget_s:
            return done, len(todo) - i
        s = time.perf_counter()
        run_chunk(cfg, chunks_dir, prefer_gpu=prefer_gpu)
        done += 1
        print(f"[{i + 1}/{len(todo)}] {cfg.tag} n={cfg.n} tx={cfg.theta_x} tz={cfg.theta_z} p={cfg.p} "
              f"{cfg.noise} seed={cfg.seed}  {time.perf_counter() - s:.0f}s", flush=True)
    return done, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run (< 1 minute)")
    ap.add_argument("--stage", choices=["all", "sim", "analyze"], default="all")
    ap.add_argument("--only", default=None, help="restrict simulation to one plan stage")
    ap.add_argument("--budget-min", type=float, default=1e9, help="stop starting chunks after this many minutes")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    args = ap.parse_args()

    if args.quick:
        base = Path(tempfile.mkdtemp(prefix="floquet_quick_"))
        configs = plan.quick_plan()
        res_dir, fig_dir = base / "results", base / "figures"
    else:
        res_dir, fig_dir = ROOT / "results", ROOT / "figures"
        stages = [args.only] if args.only else list(plan.STAGES)
        configs = [c for s in stages for c in plan.STAGES[s]()]
    chunks_dir = res_dir / "chunks"
    if args.stage in ("all", "sim"):
        done, left = simulate(chunks_dir, configs, args.budget_min * 60, prefer_gpu=not args.cpu)
        print(f"simulation: {done} chunks run, {left} remaining")
        if left:
            return
        if not args.quick:
            from floquet_simcost import zne_study
            zne_study.run(res_dir, quick=False, prefer_gpu=not args.cpu)
        else:
            from floquet_simcost import zne_study
            zne_study.run(res_dir, quick=True, prefer_gpu=not args.cpu)
    if args.stage in ("all", "analyze"):
        from floquet_simcost import report
        report.make_all(res_dir, fig_dir, quick=args.quick)
        print(f"results in {res_dir}, figures in {fig_dir}")


if __name__ == "__main__":
    main()

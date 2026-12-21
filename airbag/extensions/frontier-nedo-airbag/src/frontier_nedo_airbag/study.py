# SPDX-License-Identifier: Apache-2.0
"""Where a learned airbag solver holds: one-step error and full-trajectory drift.

``frontier.solvers.verify`` starts every step from the learned trajectory, so it measures
the error one step adds. A deployment can still drift: small one-step errors add up once
the occupant loads the cushion. This module also runs the whole trajectory with the float64
reference and compares every stepper against it over time, with and without the fallback.

    python -m frontier_nedo_airbag.study --checkpoint last.pt --case nominal --out study/

writes ``<case>.json`` with, per stepper (``learned``, ``learned+fallback``, ``baseline``):
the position error to the reference trajectory at every step (max and RMS over vertices,
m), the screening values side by side with the reference, residual ratios, fallback
rate and time per step; plus the one-step ``verify`` summary.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from frontier.solvers import Fallback, Solver, State, baseline, reference, solve, verify
from frontier.solvers.problem import Problem

from .report import compare, screening
from .scenarios import Setup, build

Stepper = Callable[[Problem, State], tuple[State, Any]]

# Evaluation cases: fixed parameters (the ranges are in scenarios.py).
NOMINAL: dict[str, Any] = {
    "cushion_radius": 0.33,
    "fabric_et": 5.0e4,
    "fabric_density": 0.2,
    "inflator_mass": 0.05,
    "fill_time": 0.03,
    "gas_temperature": 600.0,
    "vent_diameter": 0.035,
    "hub_distance": 0.30,
    "column_angle": 22.0,
    "delta_v": 15.6,
    "peak_g": 35.0,
    "fire_time": 0.015,
    "chest_excursion": 0.14,
    "tissue_mu": 8.0e3,
    "friction": 0.4,
    "fold_compression": 0.6,
    "pleat_columns": 1,
}
CASES: dict[str, dict[str, Any]] = {
    "nominal": NOMINAL,
    "inflation": NOMINAL | {"occupant": False, "delta_v": 0.0, "steps": 100},
    "occupant": NOMINAL
    | {
        "start": "inflated",
        "inflated_angle": 1.0,
        "initial_gauge_kpa": 30.0,
        "start_time": 0.03,
        "clearance": 0.01,
        "steps": 80,
    },
    "out-of-position": NOMINAL | {"hub_distance": 0.14, "chest_excursion": 0.18, "steps": 100},
}


def case_setup(case: str, **overrides: Any) -> Setup:
    return Setup(**(CASES[case] | overrides))


def load_nedo(path: str | Path, device: torch.device | str = "cpu") -> Solver:
    """A NeDO solver from a Frontier learned-solver checkpoint (any NeDO version)."""
    from frontier_nedo import NeDO

    ckpt = torch.load(path, map_location=device, weights_only=True)
    card = ckpt.get("card", {})
    params = card.get("model_params") or card.get("extra", {}).get("solver", {}).get("params")
    solver = NeDO(**(params or {})).to(device)
    solver.load_state_dict(ckpt["model"])
    solver.eval()
    return solver


def _row_errors(x: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = (x.double() - ref.double()).norm(dim=-1)
    return float(d.max()), float(d.square().mean().sqrt())


def trajectory(problem: Problem, stepper: Stepper, steps: int, label: str = "") -> dict[str, Any]:
    """Run ``steps`` steps; positions, signals, times and per-step reports."""
    from frontier.solvers.problem import Step

    state = problem.initial()
    out: dict[str, Any] = {
        "x": [state.x.detach().cpu().double()],
        "times": [0.0],
        "signals": {},
        "ratio": [],
        "fell_back": [],
        "seconds": [],
        "iterations": [],
        "diverged": False,
    }
    first = Step(state, state.x, problem.dt, state.t)
    for k, v in problem.signals(state.x, first).items():
        out["signals"][k] = [v]
    for _ in range(steps):
        t0 = time.perf_counter()
        state, report = stepper(problem, state)
        out["seconds"].append(time.perf_counter() - t0)
        if problem.diverged(state.x):
            out["diverged"] = True
            break
        out["x"].append(state.x.detach().cpu().double())
        out["times"].append(state.t)
        out["ratio"].append(report.ratio)
        out["fell_back"].append(float(report.fell_back))
        out["iterations"].append(report.iterations + report.fallback_iterations)
        here = Step(state, state.x, problem.dt, state.t)
        for k, v in problem.signals(state.x, here).items():
            out["signals"].setdefault(k, []).append(v)
        done = len(out["ratio"])
        if label and (done % 10 == 0 or done == steps):
            print(f"{label}: step {done}/{steps}, {out['seconds'][-1]:.1f} s", flush=True)
    return out


def _median(values: list[float]) -> float:
    v = sorted(x for x in values if math.isfinite(x))
    return v[len(v) // 2] if v else math.nan


def drift(candidate: dict[str, Any], ref: dict[str, Any], contact_radius: float) -> dict[str, Any]:
    """Position error to the reference trajectory over time, and screening values."""
    n = min(len(candidate["x"]), len(ref["x"]))
    err_max, err_rms = [], []
    for k in range(n):
        a, b = _row_errors(candidate["x"][k], ref["x"][k])
        err_max.append(a)
        err_rms.append(b)
    mine = screening(candidate["signals"], candidate["times"], contact_radius=contact_radius)
    theirs = screening(ref["signals"], ref["times"], contact_radius=contact_radius)
    return {
        "steps": n - 1,
        "diverged": candidate["diverged"],
        "error_max_m": err_max,
        "error_rms_m": err_rms,
        "final_error_max_m": err_max[-1],
        "final_error_rms_m": err_rms[-1],
        "worst_error_max_m": max(err_max),
        "screening": compare(mine, theirs),
        "residual_ratio_median": _median(candidate["ratio"]),
        "fallback_fraction": sum(candidate["fell_back"]) / max(len(candidate["fell_back"]), 1),
        "iterations_mean": sum(candidate["iterations"]) / max(len(candidate["iterations"]), 1),
        "seconds_per_step": sum(candidate["seconds"]) / max(len(candidate["seconds"]), 1),
        "signals": candidate["signals"],
    }


def study(
    solver: Solver,
    setup: Setup,
    *,
    iterations: int = 15,
    fallback: float = 0.05,
    fallback_iterations: int = 200,
    reference_iterations: int = 2000,
    reference_rtol: float = 1e-7,
    one_step: bool = True,
    tolerance: float = 2e-3,
    reference_file: str | Path | None = None,
) -> dict[str, Any]:
    """Learned, learned with fallback and the equal-work baseline against the reference
    trajectory, plus the one-step ``verify`` summary (with the fallback).

    ``reference_file`` keeps the reference trajectory: loaded when it exists for the same
    setup (it is the slow part), written otherwise."""
    fb = Fallback(ratio=fallback, iterations=fallback_iterations)
    steppers: dict[str, Stepper] = {
        "reference": lambda p, s: reference(
            p, s, max_iter=reference_iterations, rtol=reference_rtol
        ),
        "learned": lambda p, s: solve(solver, p, s, iterations=iterations),
        "learned+fallback": lambda p, s: solve(solver, p, s, iterations=iterations, fallback=fb),
        "baseline": lambda p, s: baseline(p, s, iterations=iterations),
    }
    runs: dict[str, dict[str, Any]] = {}
    saved = Path(reference_file) if reference_file is not None else None
    if saved is not None and saved.is_file():
        stored = torch.load(saved, weights_only=False)
        if stored.get("setup") == setup.__dict__ and stored.get("rtol") == reference_rtol:
            runs["reference"] = stored["run"]
    for name, stepper in steppers.items():
        if name in runs:
            continue
        problem = build(setup)  # fresh problem: the gas table and contact state start empty
        runs[name] = trajectory(problem, stepper, setup.steps, label=name)
        if name == "reference" and saved is not None:
            saved.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"setup": setup.__dict__, "rtol": reference_rtol, "run": runs[name]}, saved)
    radius = float(build(setup).meta["contact_radius_m"])
    ref = runs.pop("reference")
    out: dict[str, Any] = {
        "setup": setup.__dict__,
        "iterations": iterations,
        "fallback_ratio": fallback,
        "reference": {
            "residual_ratio_median": _median(ref["ratio"]),
            "residual_ratio_max": max(ref["ratio"]) if ref["ratio"] else math.nan,
            "iterations_mean": sum(ref["iterations"]) / max(len(ref["iterations"]), 1),
            "seconds_per_step": sum(ref["seconds"]) / max(len(ref["seconds"]), 1),
            "screening": screening(ref["signals"], ref["times"], contact_radius=radius),
            "signals": ref["signals"],
        },
        "drift": {name: drift(run, ref, radius) for name, run in runs.items()},
    }
    if one_step:
        out["verify"] = verify(
            solver, build(setup), iterations=iterations, fallback=fb, tolerance=tolerance
        )["summary"]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--case", choices=sorted(CASES), default="nominal")
    ap.add_argument("--out", default="airbag-study")
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--fallback", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cells", type=int, default=None)
    ap.add_argument("--occupant-resolution", type=int, default=None)
    ap.add_argument("--reference-rtol", type=float, default=1e-7)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    overrides: dict[str, Any] = {}
    if args.steps is not None:
        overrides["steps"] = args.steps
    if args.cells is not None:
        overrides["cells"] = args.cells
    if args.occupant_resolution is not None:
        overrides["occupant_resolution"] = args.occupant_resolution
    result = study(
        load_nedo(args.checkpoint),
        case_setup(args.case, **overrides),
        iterations=args.iterations,
        fallback=args.fallback,
        reference_rtol=args.reference_rtol,
        one_step=not args.no_verify,
        reference_file=Path(args.out) / f"{args.case}.reference.pt",
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.case}.json"
    path.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    for name, d in result["drift"].items():
        print(
            f"{args.case} {name}: final RMS {1e3 * d['final_error_rms_m']:.2f} mm, "
            f"worst max {1e3 * d['worst_error_max_m']:.1f} mm, "
            f"fallback {d['fallback_fraction']:.2f}, {d['seconds_per_step']:.2f} s/step"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

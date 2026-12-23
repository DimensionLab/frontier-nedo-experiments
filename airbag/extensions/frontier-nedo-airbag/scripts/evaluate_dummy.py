# SPDX-License-Identifier: Apache-2.0
"""Learned-only rollout of an airbag/dummy checkpoint against the float64 reference.

usage: evaluate_dummy.py <checkpoint> <out.json> [--case nominal] [--steps 240]
       [--iterations 15] [--max-iterations 60] [--ratio 0.05] [--device cpu|cuda]
       [--free-flight METRES] [--reference FILE] [--no-reference] [--learned FILE]
       [--frames OUT.pt] [--split N]

Every substep runs learned updates only (no fallback). Per substep the result holds the
updates, the residual ratio, whether the force test passed and the free-flight distance of
the residual on the cushion (``DummyProblem.free_flight``); against the reference it holds
what ``frontier_nedo_airbag.rollout.compare`` reports.

``--free-flight`` adds a condition to the force test: a substep goes on (up to
``--max-iterations``) until the free-flight distance of the cushion's residual is at most
that many metres. The force test alone passes while the cushion is far from converged,
because the occupant's links carry most of the gradient.

The reference trajectory is ``--reference`` (a Frontier prediction store such as a run's
``predictions/<case>.reference.zarr.tar``, or a cache of this script), else the cache next
to this script (``ref-<case>-<steps>.pt``), solved when it is missing (about two hours on a
laptop). ``--learned FILE`` compares a stored rollout instead of running one; ``--frames``
keeps this rollout in the cache's format; ``--split`` is the substep from which the
reference is not reproducible (190 for the nominal case).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from frontier.solvers import Acceptance, build_problem
from frontier.solvers.problem import State, Step
from frontier.solvers.run import Report, precise_state, solve
from frontier_train.learned_solver.rollout import run_reference

from frontier_nedo_airbag.rollout import bodies_of, compare, read
from frontier_nedo_airbag.study import load_nedo

HERE = Path(__file__).parent
CFG = HERE.parent / "src" / "frontier_nedo_airbag" / "configs" / "airbag-dummy.yaml"


def case_params(name: str) -> dict:
    cfg = yaml.safe_load(CFG.read_text())
    for c in cfg["eval"]["cases"]:
        if c["name"] == name:
            return dict(c["params"])
    raise KeyError(name)


def build(params: dict, device: str):
    gen = torch.Generator().manual_seed(1234)
    return build_problem("airbag/dummy", params, gen, torch.device(device))


def reference_rollout(a: argparse.Namespace, params: dict) -> dict | None:
    if a.no_reference:
        return None
    if a.reference:
        return read(a.reference)
    cache = HERE / f"ref-{a.case}-{a.steps}.pt"
    if not cache.exists():
        t0 = time.perf_counter()
        r = run_reference(build(params, "cpu"), steps=a.steps, record=False)
        torch.save(
            {
                "frames": [np.asarray(f, np.float64) for f in r["frames"]],
                "times": r["times"],
                "signals": r["signals"],
                "seconds": time.perf_counter() - t0,
            },
            cache,
        )
    return read(cache)


@torch.no_grad()
def settle(solver, problem, state: State, a: argparse.Namespace, acceptance, cushion):
    """One substep as :func:`frontier.solvers.solve` runs it (learned updates only, at least
    ``--iterations``, at most ``--max-iterations``), which also goes on until the cushion's
    residual would move no vertex further than ``--free-flight`` in free flight."""
    t0 = time.perf_counter()
    memory = state.memory
    if not a.no_precise:
        state = precise_state(state)
    step = problem.begin(state)
    x = step.start
    problem.moved(x, step)
    if memory is None:
        memory = solver.start(problem, step, x)
    grad = problem.gradient(x, step)
    r0 = float(grad.norm())
    scale = acceptance.scale(problem, x, step, r0)
    lo, hi = cushion
    residual, used = r0, 0
    while used < a.max_iterations:
        flight = float(problem.free_flight(grad, step.h)[lo:hi].max())
        done = acceptance.passes(residual, scale) and flight <= a.free_flight
        if (used >= a.iterations and done) or not math.isfinite(residual):
            break
        proposed, aux = solver.propose(grad, memory, problem, step)
        applied, _ = problem.limit_update(x, proposed, step)
        memory = solver.remember(memory, grad, proposed, applied, aux)
        x = x + applied.to(x.dtype)
        problem.moved(x, step)
        grad = problem.gradient(x, step)
        residual = float(grad.norm())
        used += 1
    nxt = problem.end(step, x)
    nxt.memory, nxt.memory_at = memory, nxt.x
    passed = acceptance.passes(residual, scale)
    report = Report(
        used, r0, residual, math.nan, time.perf_counter() - t0, scale=scale, passed=passed
    )
    return nxt, report


def learned_rollout(a: argparse.Namespace, problem) -> tuple[dict, dict]:
    """The rollout and its per-substep solver record."""
    solver = load_nedo(a.checkpoint, a.device)
    acceptance = Acceptance(ratio=a.ratio, mode=a.acceptance)
    lo, hi = bodies_of(problem)["cushion"]
    state = problem.initial()
    first = Step(state, state.x, problem.dt, state.t)
    frames = [problem.positions(state.x).detach().cpu().double().numpy()]
    times = [0.0]
    signals: dict[str, list[float]] = {k: [v] for k, v in problem.signals(state.x, first).items()}
    rows: list[dict] = []
    t0 = time.perf_counter()
    for k in range(a.steps):
        if a.free_flight > 0:
            state, rep = settle(solver, problem, state, a, acceptance, (lo, hi))
        else:
            state, rep = solve(
                solver,
                problem,
                state,
                iterations=a.iterations,
                acceptance=acceptance,
                max_iterations=a.max_iterations,
                precise=not a.no_precise,
            )
        if problem.diverged(state.x):
            break
        flight = problem.last_free_flight()
        rows.append(
            {
                "substep": k + 1,
                "iterations": rep.iterations,
                "ratio": rep.ratio,
                "force_ratio": rep.force_ratio,
                "passed": bool(rep.passed),
                "settled": a.free_flight <= 0 or float(flight[lo:hi].max()) <= a.free_flight,
                "fell_back": bool(rep.fell_back),
                "free_flight_cushion_um": 1e6 * float(flight[lo:hi].max()),
                "free_flight_other_um": 1e6 * float(flight[hi:].max()),
                "seconds": rep.seconds,
            }
        )
        frames.append(problem.positions(state.x).detach().cpu().double().numpy())
        times.append(state.t)
        here = Step(state, state.x, problem.dt, state.t)
        for key, value in problem.signals(state.x, here).items():
            signals.setdefault(key, []).append(value)
        if a.progress and (k + 1) % a.progress == 0:
            print(json.dumps(rows[-1]), flush=True)
    seconds = time.perf_counter() - t0
    its = np.asarray([r["iterations"] for r in rows], float)
    flight_um = np.asarray([r["free_flight_cushion_um"] for r in rows])
    ratios = np.asarray([r["ratio"] for r in rows])
    record = {
        "substeps_done": len(rows),
        "pass_fraction": float(np.mean([r["passed"] for r in rows])),
        "settled_fraction": float(np.mean([r["settled"] for r in rows])),
        "failed_substeps": [r["substep"] for r in rows if not r["passed"]],
        "fallback_fraction": float(np.mean([r["fell_back"] for r in rows])),
        "iterations": {
            "mean": float(its.mean()),
            "p90": float(np.quantile(its, 0.9)),
            "max": float(its.max()),
        },
        "residual_ratio": {
            "p50": float(np.quantile(ratios, 0.5)),
            "p90": float(np.quantile(ratios, 0.9)),
            "max": float(ratios.max()),
        },
        "free_flight_cushion_um": {
            "p50": float(np.quantile(flight_um, 0.5)),
            "p90": float(np.quantile(flight_um, 0.9)),
            "max": float(flight_um.max()),
        },
        "ms_per_substep": 1e3 * seconds / max(len(rows), 1),
        "ms_per_iteration": 1e3 * seconds / max(its.sum(), 1),
        "per_substep": rows,
    }
    rollout = {
        "frames": np.stack(frames),
        "times": np.asarray(times),
        "signals": {k: np.asarray(v, float) for k, v in signals.items() if len(v) == len(times)},
    }
    return rollout, record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--case", default="nominal")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--max-iterations", type=int, default=60)
    ap.add_argument("--ratio", type=float, default=0.05)
    ap.add_argument("--acceptance", default="force")
    ap.add_argument("--free-flight", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-precise", action="store_true")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--reference", default="")
    ap.add_argument("--learned", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--progress", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    params = case_params(a.case)
    out: dict = {"checkpoint": Path(a.checkpoint).name, "case": a.case, "settings": vars(a)}
    ref = reference_rollout(a, params)
    if a.learned:
        rollout = read(a.learned)
        bodies = rollout.get("bodies") or (ref or {}).get("bodies")
        dt = float(rollout["times"][1] - rollout["times"][0])
    else:
        problem = build(params, a.device)
        rollout, record = learned_rollout(a, problem)
        out.update(record)
        bodies, dt = bodies_of(problem), problem.dt
        if a.frames:
            torch.save(
                {
                    "frames": list(rollout["frames"]),
                    "times": rollout["times"].tolist(),
                    "signals": {k: v.tolist() for k, v in rollout["signals"].items()},
                    "bodies": bodies,
                },
                a.frames,
            )
    if ref is not None:
        out["against_reference"] = compare(
            rollout,
            ref,
            bodies=bodies,
            ignition=round(float(params["fire_time"]) / dt),
            split=a.split or None,
        )
    Path(a.out).write_text(json.dumps(out, indent=2, default=float))
    brief = {k: v for k, v in out.items() if k not in ("settings", "per_substep")}
    print(json.dumps(brief, indent=1, default=float))


if __name__ == "__main__":
    main()

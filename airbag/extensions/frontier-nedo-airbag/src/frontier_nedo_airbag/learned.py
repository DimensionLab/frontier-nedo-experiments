# SPDX-License-Identifier: Apache-2.0
"""The trained airbag solver shipped with the extension, and its default: four substeps.

The model (``models/airbag.pt``, weights and a card, loaded without pickle) is a NeDO
network trained on the airbag scenarios on the energy alone. It runs every time step as
``SUBSTEPS`` substeps (``substeps`` scenario parameter: ``dt`` divided, ``steps`` multiplied).
Whole time steps do not meet the bar: on ``airbag/occupant`` the residual ratio stays at
0.02-0.045 and the position error at 23-25 mm against a 2 mm tolerance, whatever the model.
In four substeps the same model reaches a ratio of 1e-2 in about 0.3 s per substep with an
error under 0.03 mm.

What the default claims depends on the state precision: with float64 state it reaches
1e-3 of the starting residual on most substeps; with float32 state the round-off floor of
the airbag's energy is about 6e-3 (1.2e-2 for the worst steps), so it claims 1e-2 only.

The default runs as a PyTorch step. Export to an ONNX bundle, FMU or HTTP service is not
available yet: an exported step keeps every pair-contact candidate as a fixed set, and the
cushion's self-contact has about 1.96 million candidate pairs against the export's limit of
250 000. The export needs contact detection outside the graph first.

    python -m frontier_nedo_airbag.learned --macro-steps 4 --out run.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import torch
from frontier.solvers import State
from frontier.solvers.problem import Problem
from frontier.solvers.run import minimise
from frontier_nedo import NeDO

MODEL = "models/airbag.pt"
#: the airbag/dummy model: a NeDO trained on the seated, belted occupant dummy (needs the
#: ``occupant`` extra: ``pip install 'frontier-nedo-airbag[occupant]'``); its card holds the
#: held-out numbers, learned-only and with the fallback
DUMMY_MODEL = "models/airbag-dummy.pt"
SUBSTEPS = 4
# iterations a substep's solver memory is trained for; a substep stops at its target ratio
# or after MAX_ITERATIONS
ITERATIONS = 15
MAX_ITERATIONS = 4 * ITERATIONS
# residual ratio the default claims, by state precision
TARGET = {"float64": 1e-3, "float32": 1e-2}
# above this ratio after MAX_ITERATIONS a substep goes to the classical fallback (L-BFGS)
FALLBACK_RATIO = 0.05
FALLBACK_ITERATIONS = 200

DEPLOYMENT: dict[str, Any] = {
    "runtime": "pytorch",
    "export": {
        "available": True,
        "forms": ["onnx", "http"],
        "mode": "iteration",
        "how": "frontier_nedo_airbag.learned.export_bundle (needs frontier-deploy)",
        "note": (
            "iteration mode: the runtime loops one learned update at a time, re-detects the "
            "cushion's self-contact at the query radius and passes only the pairs found; "
            "an FMU of an iteration-mode bundle is not available yet"
        ),
    },
    "whole_steps": (
        "whole time steps do not meet the bar: residual ratio 0.02-0.045 and position "
        "error 23-25 mm against a 2 mm tolerance on airbag/occupant"
    ),
}

_NEDO_PARAMS = ("width", "depth", "history", "initial_scale", "pool", "cells")


def card(model: str = MODEL) -> dict[str, Any]:
    """The card stored with a shipped model (default: the airbag model)."""
    with as_file(files(__package__ or "frontier_nedo_airbag") / model) as path:
        return dict(torch.load(path, map_location="cpu", weights_only=True)["card"])


def airbag_solver(model: str = MODEL) -> NeDO:
    """A shipped model (default: the airbag model), in evaluation mode on the CPU;
    ``airbag_solver(DUMMY_MODEL)`` for ``airbag/dummy``."""
    with as_file(files(__package__ or "frontier_nedo_airbag") / model) as path:
        data = torch.load(path, map_location="cpu", weights_only=True)
    params = data["card"]["model_params"]
    solver = NeDO(**{k: v for k, v in params.items() if k in _NEDO_PARAMS})
    solver.load_state_dict(data["model"])
    return solver.eval()


def substepped(params: dict[str, Any], substeps: int = SUBSTEPS) -> dict[str, Any]:
    """Scenario parameters for the default: ``params`` with ``substeps`` set."""
    return dict(params) | {"substeps": substeps}


@torch.no_grad()
def substep(
    solver: NeDO,
    problem: Problem,
    state: State,
    *,
    target: float,
    max_iterations: int = MAX_ITERATIONS,
    fallback_ratio: float | None = FALLBACK_RATIO,
) -> tuple[State, dict[str, Any]]:
    """One substep: learned updates until the residual falls to ``target`` of its start (or
    ``max_iterations``), then L-BFGS when it is still above ``fallback_ratio``. The solver
    memory carries over in the state."""
    t0 = time.perf_counter()
    step = problem.begin(state)
    x = step.start
    problem.moved(x, step)
    memory = state.memory if state.memory is not None else solver.start(problem, step, x)
    grad = problem.gradient(x, step)
    r0 = float(grad.norm())
    used = 0
    while used < max_iterations and r0 > 0 and float(grad.norm()) > target * r0:
        proposed, aux = solver.propose(grad, memory, problem, step)
        applied, _ = problem.limit_update(x, proposed, step)
        memory = solver.remember(memory, grad, proposed, applied, aux)
        x = x + applied
        problem.moved(x, step)
        grad = problem.gradient(x, step)
        used += 1
    learned = float(grad.norm()) / r0 if r0 > 0 else 0.0
    # ``not <=`` so a NaN or infinite residual falls back too, from the substep's start
    fell_back = fallback_ratio is not None and not learned <= fallback_ratio
    ratio = learned
    if fell_back:
        if not bool(torch.isfinite(x).all()):
            x = step.start
            problem.moved(x, step)
            memory = None  # as non-finite as the iterate: the next substep starts it anew
        x, _, _ = minimise(
            problem,
            x,
            step,
            max_iter=FALLBACK_ITERATIONS,
            tolerance=float(fallback_ratio or 0.0) * r0,
        )
        ratio = float(problem.gradient(x, step).norm()) / r0
    nxt = problem.end(step, x)
    nxt.memory = memory
    row = {
        "iterations": used,
        "learned_residual_ratio": learned,
        "residual_ratio": ratio,
        "fell_back": bool(fell_back),
        "seconds": time.perf_counter() - t0,
    }
    return nxt, row


def run(
    problem: Problem,
    macro_steps: int,
    *,
    solver: NeDO | None = None,
    dtype: str = "float64",
    fallback_ratio: float | None = FALLBACK_RATIO,
) -> dict[str, Any]:
    """Step ``problem`` (built with ``substeps``) for ``macro_steps`` time steps with the
    shipped model; one row per substep with its residual ratio, iterations and whether the
    fallback ran, and the deployment notice."""
    if dtype not in TARGET:
        raise ValueError(f"dtype must be one of {sorted(TARGET)}, got {dtype!r}")
    n = int(getattr(problem, "substeps", 1))
    solver = solver or airbag_solver()
    cast = getattr(torch, dtype)
    state = problem.initial()
    aux = None if state.aux is None else {k: a.double() for k, a in state.aux.items()}
    state = State(
        state.x.to(cast), None if state.v is None else state.v.to(cast), state.t, state.index,
        aux=aux,
    )  # fmt: skip
    rows = []
    for k in range(min(macro_steps * n, problem.steps)):
        state, row = substep(
            solver, problem, state, target=TARGET[dtype], fallback_ratio=fallback_ratio
        )
        rows.append({"macro_step": k // n, "substep": k % n, **row})
    learned = [r["learned_residual_ratio"] for r in rows]
    return {
        "substeps": n,
        "macro_dt": float(getattr(problem, "macro_dt", problem.dt * n)),
        "dt": problem.dt,
        "state_dtype": dtype,
        "claimed_residual_ratio": TARGET[dtype],
        "fallback_ratio": fallback_ratio,
        "deployment": DEPLOYMENT,
        "summary": {
            "substeps_run": len(rows),
            "learned_ratio_max": max(learned) if learned else math.nan,
            "at_claim": sum(r <= TARGET[dtype] for r in learned),
            "fallback_substeps": sum(r["fell_back"] for r in rows),
            "seconds": sum(r["seconds"] for r in rows),
        },
        "rows": rows,
    }


# the occupant evaluation case of configs/airbag.yaml (12 time steps in the default's check)
OCCUPANT: dict[str, Any] = {
    "cushion_radius": 0.33, "fabric_et": 5.0e4, "fabric_density": 0.2, "inflator_mass": 0.05,
    "fill_time": 0.03, "gas_temperature": 600.0, "vent_diameter": 0.035, "column_angle": 22.0,
    "tissue_mu": 8.0e3, "friction": 0.4, "fold_compression": 0.6, "pleat_columns": 1,
    "delta_v": 15.6, "peak_g": 35.0, "fire_time": 0.015, "chest_excursion": 0.14,
    "inflated_angle": 1.0, "initial_gauge_kpa": 30.0, "start_time": 0.03, "clearance": 0.01,
}  # fmt: skip


def dummy_case(name: str = "nominal") -> dict[str, Any]:
    """Parameters of an evaluation case of ``configs/airbag-dummy.yaml``."""
    import yaml

    config = files(__package__ or "frontier_nedo_airbag") / "configs" / "airbag-dummy.yaml"
    cases = yaml.safe_load(config.read_text())["eval"]["cases"]
    params = next(c["params"] for c in cases if c["name"] == name)
    # YAML 1.1 reads 5.0e4 (no sign) as text
    return {k: float(v) if isinstance(v, str) else v for k, v in params.items()}


def export_bundle(
    out: str | Path,
    params: dict[str, Any] | None = None,
    *,
    macro_steps: int = 12,
    verify_steps: int = 8,
    model: str = MODEL,
) -> dict[str, Any]:
    """Export a shipped model as an iteration-mode bundle with frontier-deploy: the default's
    rules (float32 target, at most :data:`MAX_ITERATIONS` updates, fallback above
    :data:`FALLBACK_RATIO`), contact detected by the runtime. The airbag model is exported
    on ``airbag/occupant`` (``params`` over :data:`OCCUPANT`), ``DUMMY_MODEL`` on
    ``airbag/dummy`` (``params`` over the nominal case). Returns the bundle's manifest,
    whose ``verification`` holds the parity with PyTorch over ``verify_steps`` steps."""
    from frontier.solvers import registry
    from frontier_deploy.learned_solver import export_solver

    from .scenarios import PROBLEMS

    registry.register(registry.PROBLEMS, "airbag", PROBLEMS)
    scenario, base = ("dummy", dummy_case()) if model == DUMMY_MODEL else ("occupant", OCCUPANT)
    values = substepped(base | {"steps": macro_steps} | dict(params or {}))
    with as_file(files(__package__ or "frontier_nedo_airbag") / model) as path:
        return export_solver(
            airbag_solver(model),
            f"airbag/{scenario}",
            values,
            out,
            iterations=MAX_ITERATIONS,
            fallback_iterations=FALLBACK_ITERATIONS,
            fallback_ratio=FALLBACK_RATIO,
            verify_steps=verify_steps,
            fields=False,
            mode="iteration",
            target_ratio=TARGET["float32"],
            card=card(model),
            checkpoint=path,
        )


def main(argv: list[str] | None = None) -> None:
    from frontier.solvers import build_problem, registry

    from .scenarios import PROBLEMS

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--params", type=json.loads, default={}, help="JSON over the case's parameters")
    ap.add_argument("--macro-steps", type=int, default=4)
    ap.add_argument("--dtype", choices=sorted(TARGET), default="float64")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--export", action="store_true", help="Write an iteration-mode bundle to --out instead"
    )
    ap.add_argument(
        "--model",
        choices=("airbag", "airbag-dummy"),
        default="airbag",
        help="With --export: the shipped model (airbag-dummy needs the occupant extra)",
    )
    ap.add_argument("--verify-steps", type=int, default=8, help="With --export: parity steps")
    args = ap.parse_args(argv)
    if args.model != "airbag" and not args.export:
        ap.error("--model airbag-dummy goes with --export; its rollouts run through the configs")
    if args.export:
        manifest = export_bundle(
            args.out,
            args.params,
            macro_steps=args.macro_steps,
            verify_steps=args.verify_steps,
            model=f"models/{args.model}.pt",
        )
        print(json.dumps({"out": str(args.out), "passed": manifest["verification"]["passed"]}))
        return
    registry.register(registry.PROBLEMS, "airbag", PROBLEMS)
    params = substepped(OCCUPANT | {"steps": args.macro_steps} | args.params)
    problem = build_problem("airbag/occupant", params)
    out = run(problem, args.macro_steps, dtype=args.dtype)
    args.out.write_text(json.dumps(out, indent=1))
    s = out["summary"]
    print(
        f"{s['substeps_run']} substeps, {s['at_claim']} at {out['claimed_residual_ratio']:g}, "
        f"{s['fallback_substeps']} fell back, {s['seconds']:.1f} s"
    )


if __name__ == "__main__":
    main()

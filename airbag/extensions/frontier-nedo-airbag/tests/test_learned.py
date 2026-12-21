# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch
from frontier.solvers import build_problem, registry

from frontier_nedo_airbag import PROBLEMS
from frontier_nedo_airbag.learned import (
    DEPLOYMENT,
    DUMMY_MODEL,
    OCCUPANT,
    SUBSTEPS,
    TARGET,
    airbag_solver,
    card,
    run,
    substep,
    substepped,
)

registry.register(registry.PROBLEMS, "airbag", PROBLEMS)  # also works before installation


@pytest.mark.parametrize("scenario", ["inflation", "deploy", "occupant", "out_of_position"])
def test_substeps_divide_the_time_step(scenario: str) -> None:
    params = {"cells": 8, "occupant_resolution": 5, "steps": 3, "seed": 0}
    whole = build_problem(f"airbag/{scenario}", params)
    split = build_problem(f"airbag/{scenario}", params | {"substeps": 4})
    assert split.dt == pytest.approx(whole.dt / 4)
    assert split.steps == 4 * whole.steps
    assert split.macro_dt == pytest.approx(whole.dt)  # type: ignore[attr-defined]
    assert whole.substeps == 1 and split.substeps == 4  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="substeps"):
        build_problem(f"airbag/{scenario}", params | {"substeps": 0})


def test_shipped_model_loads_without_pickle() -> None:
    meta = card()
    assert meta["substeps"] == SUBSTEPS
    solver = airbag_solver()
    assert sum(p.numel() for p in solver.parameters()) == 113380


def test_dummy_model_loads_and_states_its_result() -> None:
    meta = card(DUMMY_MODEL)
    assert meta["scenarios"] == ["airbag/dummy"] and meta["substeps"] == SUBSTEPS
    assert meta["install"] == "pip install 'frontier-nedo-airbag[occupant]'"
    held = meta["held_out"]
    assert "NaN at substep 130" in held["before_fix"]["learned_only"]
    assert held["learned_only"]["steps_completed"] == 240
    assert held["learned_only"]["fallback_fraction"] == 0.0
    assert held["assisted"]["fallback_substeps"] == [5, 6, 7, 8, 9, 12, 13, 191]
    assert "not claimed to improve" in meta["result"]
    solver = airbag_solver(DUMMY_MODEL)
    assert sum(p.numel() for p in solver.parameters()) == 113380


def test_default_steps_in_substeps_and_reports_each_one() -> None:
    # one occupant time step in four substeps, float32 state: every substep reaches the
    # ratio float32 claims with the learned step alone
    problem = build_problem("airbag/occupant", substepped(OCCUPANT | {"steps": 1}))
    out = run(problem, 1, dtype="float32")
    assert out["substeps"] == SUBSTEPS and len(out["rows"]) == SUBSTEPS
    assert [r["substep"] for r in out["rows"]] == list(range(SUBSTEPS))
    for row in out["rows"]:
        assert row["learned_residual_ratio"] <= TARGET["float32"], row
        assert row["fell_back"] is False
    assert out["claimed_residual_ratio"] == 1e-2
    assert out["deployment"]["runtime"] == "pytorch"
    assert out["deployment"]["export"]["available"] is True
    assert out["deployment"]["export"]["mode"] == "iteration"
    assert "fmu" not in out["deployment"]["export"]["forms"]
    assert out["macro_dt"] == pytest.approx(problem.dt * SUBSTEPS)


def test_float64_claims_1e_3() -> None:
    assert TARGET == {"float64": 1e-3, "float32": 1e-2}
    assert "whole time steps do not meet the bar" in DEPLOYMENT["whole_steps"]
    with pytest.raises(ValueError, match="dtype"):
        run(build_problem("airbag/occupant", substepped(OCCUPANT | {"steps": 1})), 1, dtype="half")
    assert torch.get_default_dtype() == torch.float32


def test_a_non_finite_learned_substep_falls_back_from_the_start() -> None:
    # NaN compares false with any ratio: the fallback must still take the substep, and from
    # its start, since L-BFGS cannot recover a NaN iterate
    solver = airbag_solver()
    propose = solver.propose

    def broken(grad, memory, problem, step):  # type: ignore[no-untyped-def]
        proposed, aux = propose(grad, memory, problem, step)
        return torch.full_like(proposed, float("nan")), aux

    solver.propose = broken  # type: ignore[method-assign]
    problem = build_problem("airbag/occupant", substepped(OCCUPANT | {"steps": 1}))
    state = problem.initial()
    nxt, row = substep(solver, problem, state, target=TARGET["float64"])
    assert row["fell_back"] is True
    # L-BFGS gets FALLBACK_ITERATIONS from the substep's start: it lowers the residual but
    # does not always reach the fallback ratio in that budget
    assert row["residual_ratio"] < 1.0
    assert bool(torch.isfinite(nxt.x).all())
    assert nxt.memory is None


def test_dummy_signals_compute_in_float64_unless_exported() -> None:
    from types import SimpleNamespace

    from frontier_nedo_airbag.dummy import SignalPrecision

    wide = SignalPrecision()
    x = torch.zeros(3, 3, dtype=torch.float32)
    assert wide(x) == torch.float64  # no problem yet
    wide.problem = SimpleNamespace(_export=False)  # type: ignore[assignment]
    assert wide(x) == torch.float64
    wide.problem = SimpleNamespace(_export=True)  # type: ignore[assignment]
    assert wide(x) == torch.float32  # ONNX Runtime's atan is float32 only

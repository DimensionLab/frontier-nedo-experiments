# SPDX-License-Identifier: Apache-2.0
"""The guidewire's fast step: the windowed vessel search and the compiled learned step."""

import pytest
import torch
from frontier.solvers import Acceptance, build_problem, registry, solve

from frontier_nedo_surgical import PROBLEMS
from frontier_nedo_surgical.guidewire import BarrierLumen
from frontier_nedo_surgical.learned import (
    GUIDEWIRE_CONTACT_WINDOW,
    GUIDEWIRE_ITERATIONS,
    guidewire_solver,
)

registry.register("frontier.problems", "surgical", PROBLEMS)

FILM = {"roll_rate": 2.0, "vessel_radius": 0.002, "bend_radius_1": 0.02, "bend_angle_1": 1.2,
        "bend_radius_2": 0.015, "bend_angle_2": 0.8, "tip_angle": 0.6, "tip_start": -0.01,
        "friction": 0.1}  # fmt: skip


def _problem(speed: float, window: int, steps: int = 40):
    return build_problem(
        "surgical/guidewire_insertion",
        {**FILM, "speed": speed, "steps": steps, "contact_window": window},
        torch.Generator().manual_seed(0),
    )


def _lumen(problem) -> BarrierLumen:
    return next(t for t in problem.terms if isinstance(t, BarrierLumen))


@pytest.mark.parametrize("speed", [0.005, 0.05])
def test_windowed_search_is_the_full_search(speed: float) -> None:
    # the deployed window gives the same steps as searching every centreline segment, at the
    # slowest and the fastest push of the speed range (rolled at 2 rad/s)
    steps = 40
    runs = {}
    for window in (0, GUIDEWIRE_CONTACT_WINDOW):
        problem, solver = _problem(speed, window, steps), guidewire_solver()
        state, xs = problem.initial(), []
        with torch.no_grad():
            for _ in range(steps):
                state, _ = solve(
                    solver,
                    problem,
                    state,
                    iterations=GUIDEWIRE_ITERATIONS,
                    max_iterations=60,
                    acceptance=Acceptance(0.05),
                    precise=True,
                )
                xs.append(state.x)
        runs[window] = torch.stack(xs)
    assert torch.equal(runs[0], runs[GUIDEWIRE_CONTACT_WINDOW])


def test_window_covers_a_step_of_motion() -> None:
    # gaps and normals from the window equal the full search for points moved up to 1 mm
    # (more than a step moves at 50 mm/s) from where the window was set
    problem = _problem(0.05, GUIDEWIRE_CONTACT_WINDOW)
    lumen = _lumen(problem)
    state = problem.initial()
    step = problem.begin(state)
    ctx = problem.context(step)  # pyright: ignore[reportAttributeAccessIssue]
    lumen.lag(step.start, ctx)
    assert f"{lumen.name}/window" in ctx.lagged
    p = step.start[lumen.vertices]
    gen = torch.Generator().manual_seed(1)
    for _ in range(8):
        q = p + 1e-3 * torch.nn.functional.normalize(torch.randn(p.shape, generator=gen), dim=-1)
        windowed = lumen.gap_normal(q, ctx)
        full = BarrierLumen.gap_normal(lumen, q, type(ctx)(**{**vars(ctx), "lagged": {}}))
        assert torch.equal(windowed[0], full[0]) and torch.equal(windowed[1], full[1])


def test_compiled_step_follows_the_eager_step() -> None:
    compiled = pytest.importorskip("frontier_deploy.compiled_step")
    acc = Acceptance(0.05)
    eager_problem, fast_problem = _problem(0.02, 0, 6), _problem(0.02, GUIDEWIRE_CONTACT_WINDOW, 6)
    fast = compiled.CompiledStep.build(
        guidewire_solver(), fast_problem, precise=True, backend="graph"
    )
    solver = guidewire_solver()
    a, b = eager_problem.initial(), fast_problem.initial()
    with torch.no_grad():
        for _ in range(6):
            a, ra = solve(
                solver,
                eager_problem,
                a,
                iterations=GUIDEWIRE_ITERATIONS,
                max_iterations=300,
                acceptance=acc,
                precise=True,
            )
            b, rb = fast.solve(
                b, iterations=GUIDEWIRE_ITERATIONS, max_iterations=300, acceptance=acc
            )
            assert ra.passed and rb.passed
            # float32 network arithmetic in another order: the same step to well below the
            # 0.5 mm accuracy target
            assert float((a.x - b.x).norm(dim=-1).max()) < 2e-5

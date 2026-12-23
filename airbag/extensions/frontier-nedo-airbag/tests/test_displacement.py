# SPDX-License-Identifier: Apache-2.0
"""The airbag gas in the displacement form: same float64 solution, float32 storage limit."""

from __future__ import annotations

import pytest
import torch
from frontier.solvers import reference, registry
from frontier_nedo import Problem
from frontier_nedo.energy import MembraneNeoHookean, stable_lame
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.precision import converged, floor, term_errors
from frontier_nedo.shapes import icosphere

from frontier_nedo_airbag import PROBLEMS, Setup, build
from frontier_nedo_airbag.gas import InflatorVentGas, enclosed_volume

registry.register(registry.PROBLEMS, "airbag", PROBLEMS)

ORIGIN = torch.tensor([1.3, -0.7, 0.9], dtype=torch.float64)


def cushion() -> Problem:
    pts, tris = icosphere(2, 0.1)
    pts = pts.double() + ORIGIN
    pinned = pts[:, 2] < ORIGIN[2] - 0.09
    scene = Scene([Body("cushion", pts, triangles=tris, pinned=pinned, density=0.3)])
    mu, lam = stable_lame(5e8, 0.3, membrane=True)
    gas = InflatorVentGas(
        tris,
        initial_volume=float(enclosed_volume(pts - ORIGIN, tris)),
        initial_pressure=1.1e5,
        inflator_mass=0.01,
        fill_time=0.02,
        vent_area=1e-4,
        dt=1e-3,
    )
    return Problem(
        "cushion",
        scene,
        [MembraneNeoHookean(scene, scene.triangles, mu * 1e-3, lam * 1e-3), gas],
        dt=1e-3,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        quasi_static=True,
        meta={"reference": "newton"},
    )


@pytest.fixture(scope="module")
def pair():
    absolute, shifted = cushion(), cushion().use_displacement()
    return absolute, shifted, converged(absolute), converged(shifted)


@pytest.mark.simulation
def test_float64_solution_is_the_same_in_both_forms(pair) -> None:
    absolute, shifted, ca, cd = pair
    moved = float((ca.x - absolute.scene.rest.double()).norm(dim=-1).max())
    assert moved > 1e-4
    assert cd.r0 == pytest.approx(ca.r0, rel=1e-9)
    xd = shifted.positions(cd.x)
    assert float((ca.x - xd).norm(dim=-1).max()) <= 1e-9 * moved


@pytest.mark.simulation
def test_gas_is_within_twice_its_float32_storage_limit(pair) -> None:
    _, shifted, _, cd = pair
    for r in term_errors(shifted, cd):
        assert r["error"] <= 2.0 * r["storage"] + 1e-6 * r["r0"], r


@pytest.mark.simulation
def test_the_float32_floor_drops(pair) -> None:
    absolute, shifted, ca, cd = pair
    assert floor(shifted, cd) < floor(absolute, ca)


@pytest.mark.simulation
def test_gas_state_advances_along_a_displacement_rollout() -> None:
    problem = build(Setup(occupant=False, delta_v=0.0, cells=8, steps=3)).use_displacement()
    gas = next(t for t in problem.terms if isinstance(t, InflatorVentGas))
    state = problem.initial()
    masses = []
    for _ in range(3):
        state, _ = reference(problem, state, max_iter=200)
        step = problem.begin(state)
        masses.append(float(gas.step_q(problem.context(step))[0]) / gas.rt)
    assert masses[0] < masses[1] < masses[2]

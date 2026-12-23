# SPDX-License-Identifier: Apache-2.0
"""Airbag problems: gas model, cushion geometry, scenarios, screening and the study."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest
import torch
from frontier.solvers import build_problem, reference, registry
from frontier_nedo import NeDO
from frontier_nedo import Problem as NedoProblem
from frontier_nedo.energy import StepContext

from frontier_nedo_airbag import PROBLEMS, Setup, build, screening
from frontier_nedo_airbag.gas import InflatorVentGas, enclosed_volume, orifice_mass_flow
from frontier_nedo_airbag.geometry import accordion_fold, cushion_mesh, inflate
from frontier_nedo_airbag.study import case_setup, study

registry.register(registry.PROBLEMS, "airbag", PROBLEMS)  # also works before installation

F64 = torch.float64
COARSE = {"cells": 8, "occupant_resolution": 5}


# ---------------------------------------------------------------------------------------------
# gas


def test_orifice_flow_is_continuous_at_the_choke_point():
    g, p_amb = 1.4, 101_325.0
    critical = ((g + 1) / 2) ** (g / (g - 1))
    below = orifice_mass_flow(p_amb * critical * (1 - 1e-7), p_amb, 1e-3, 0.65, g, 297.0, 600.0)
    above = orifice_mass_flow(p_amb * critical * (1 + 1e-7), p_amb, 1e-3, 0.65, g, 297.0, 600.0)
    assert below == pytest.approx(above, rel=1e-4)
    assert orifice_mass_flow(p_amb, p_amb, 1e-3, 0.65, g, 297.0, 600.0) == 0.0


def sphere_mesh() -> tuple[torch.Tensor, torch.Tensor]:
    from frontier_nedo.shapes import icosphere

    pts, tris = icosphere(2, 0.1)
    return pts.double(), tris


def test_gas_force_is_the_gauge_pressure():
    pts, tris = sphere_mesh()
    volume = float(enclosed_volume(pts, tris))
    assert volume == pytest.approx(4 / 3 * math.pi * 0.1**3, rel=0.05)
    gas = InflatorVentGas(
        tris,
        initial_volume=volume,
        initial_pressure=1.3e5,
        inflator_mass=0.0,
        fill_time=0.03,
        vent_area=0.0,
    )
    ctx = StepContext(pts, torch.zeros_like(pts), pts, 1e-3, 1e-3)
    ctx.aux["gas/q"] = torch.tensor([gas.q0, gas.q0], dtype=torch.float64)
    x = pts.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(gas.energy(x, ctx), x)
    (dvdx,) = torch.autograd.grad(enclosed_volume(x, tris), x)
    gauge = 1.3e5 - 101_325.0
    assert torch.allclose(-grad, gauge * dvdx, rtol=1e-6, atol=1e-6)


def test_fill_curve_and_vent_loss():
    pts, tris = sphere_mesh()
    gas = InflatorVentGas(
        tris,
        initial_volume=float(enclosed_volume(pts, tris)),
        inflator_mass=0.05,
        fill_time=0.03,
        fire_time=0.01,
        vent_area=2e-3,
    )
    assert gas.inflator_mass_at(0.0) == 0.0
    assert gas.inflator_mass_at(0.025) == pytest.approx(0.025)
    assert gas.inflator_mass_at(1.0) == pytest.approx(0.05)
    # one step at full pressure: the vent removes mass, Q falls
    volume = enclosed_volume(pts, tris)
    q_start = 3e5 * volume
    q_end = gas._next_q(q_start, volume, torch.tensor(0.5, dtype=torch.float64), 1e-3)
    assert float(q_end) < float(q_start)
    # the tensor vent flow is the float one, choked and subsonic
    for p in (1.2e5, 1.5e5, 3e5):
        want = gas.vent_mass_flow(p)
        from frontier_nedo_airbag.gas import orifice_mass_flow_tensor

        flow = orifice_mass_flow_tensor(
            torch.tensor(p, dtype=torch.float64), gas.p_amb, gas.vent_area, gas.vent_cd,
            gas.gamma, gas.r_gas, gas.t_gas,
        )  # fmt: skip
        assert float(flow) == pytest.approx(want, rel=1e-12)


@pytest.mark.simulation
def test_gas_state_advances_along_a_rollout():
    problem = build(Setup(occupant=False, delta_v=0.0, cells=8, steps=3))
    gas = next(t for t in problem.terms if isinstance(t, InflatorVentGas))
    state = problem.initial()
    masses = []
    for _ in range(3):
        state, _ = reference(problem, state, max_iter=200)
        step = problem.begin(state)
        masses.append(float(gas.step_q(problem.context(step))[0]) / gas.rt)
    assert masses[0] < masses[1] < masses[2]  # the inflator has started


# ---------------------------------------------------------------------------------------------
# geometry


@pytest.mark.parametrize("cells", [8, 16])
def test_cushion_is_a_closed_outward_surface(cells):
    pts, tris, rear, column = cushion_mesh(0.33, cells, 0.04)
    edges = Counter()
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(min(a, b), max(a, b))] += 1
    assert set(edges.values()) == {2}
    assert float(enclosed_volume(torch.as_tensor(pts), torch.as_tensor(tris))) > 0
    assert rear.sum() > (~rear).sum()  # the rim seam belongs to the rear panel
    assert column.min() == 0 and column.max() == cells


def edge_lengths(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    e = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    return np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)


def test_the_fold_strains_no_triangle_of_flat_panels():
    pts, tris, _, column = cushion_mesh(0.33, 16, 1e-9)  # flat panels: an exact isometry
    folded = accordion_fold(pts, column, 16, compression=0.6, pleat_columns=1, strip_columns=2)
    assert np.allclose(edge_lengths(folded, tris), edge_lengths(pts, tris), rtol=1e-6)
    width = folded[:, 0].max() - folded[:, 0].min()
    assert width < 0.75 * (pts[:, 0].max() - pts[:, 0].min())


def test_inflated_caps_keep_the_meridians():
    pts, tris, rear, _ = cushion_mesh(0.33, 16, 0.0)
    out = inflate(pts, rear, 0.33, 1.0)
    r = np.hypot(pts[:, 0], pts[:, 1])
    centre = np.where(rear, 0.0, out[:, 2].max())
    arc = np.where(
        r > 0, 0.33 / 1.0 * np.arccos(np.clip(1 - np.abs(out[:, 2] - centre) / 0.33, -1, 1)), 0
    )
    assert np.allclose(arc, r, atol=1e-9)
    assert float(enclosed_volume(torch.as_tensor(out), torch.as_tensor(tris))) > 0.03


# ---------------------------------------------------------------------------------------------
# scenarios


@pytest.mark.parametrize(
    "name",
    [
        # building the dummy settles it in the seat
        pytest.param(n, marks=pytest.mark.simulation) if n == "dummy" else n
        for n in sorted(PROBLEMS)
    ],
)
def test_scenarios_build_clear_and_finite(name):
    if name == "dummy":
        pytest.importorskip("newton")  # the occupant loads through frontier-nedo[articulated]
    gen = torch.Generator().manual_seed(3)
    problem = build_problem(f"airbag/{name}", COARSE, gen)
    assert isinstance(problem, NedoProblem)
    state = problem.initial()
    step = problem.begin(state)
    assert torch.isfinite(problem.energy(step.start, step))
    assert torch.isfinite(problem.gradient(step.start, step)).all()
    for pair in problem.pair_contacts:  # nothing starts inside the contact radius
        pair.detect(state.x)
        assert pair.stats(state.x)["min_distance"] > pair.r
    for contact in problem.obstacle_contacts:
        assert float(contact.distances(state.x, problem.context(step)).min()) > 0
    signals = problem.signals(state.x, step)
    assert {"pressure_kpa", "volume_l", "gas_mass_g", "deploy_depth_mm"} <= set(signals)
    if name != "inflation":
        assert {"head_force_n", "torso_force_n", "head_accel_g"} <= set(signals)
    geometry = problem.geometry()
    assert geometry is not None
    assert geometry.scene["domain"] == "airbag"


def test_occupant_case_starts_inflated_and_pressurised():
    problem = build(case_setup("occupant", **COARSE))
    state = problem.initial()
    signals = problem.signals(state.x, problem.begin(state))
    assert signals["volume_l"] > 25.0
    assert signals["pressure_kpa"] == pytest.approx(30.0, rel=1e-3)


@pytest.mark.simulation
def test_inflation_inflates():
    problem = build(
        Setup(occupant=False, delta_v=0.0, cells=8, steps=10, fill_time=0.01, fire_time=0.0)
    )
    state = problem.initial()
    v0 = problem.signals(state.x, problem.begin(state))["volume_l"]
    for _ in range(8):
        state, _ = reference(problem, state, max_iter=150)
    signals = problem.signals(state.x, problem.begin(state))
    assert signals["volume_l"] > 2 * v0
    assert signals["pressure_kpa"] > 0.0


def test_screening_values():
    out = screening(
        {"pressure_kpa": [0.0, 30.0, 20.0], "head_hub_clearance_mm": [100.0, 12.0, 50.0]},
        [0.0, 1e-3, 2e-3],
        contact_radius=0.006,
    )
    assert out["airbag/peak_pressure_kpa"] == 30.0
    assert out["airbag/peak_pressure_kpa_time_ms"] == pytest.approx(1.0)
    assert out["airbag/bottoming_out"] == 1.0


@pytest.mark.simulation
def test_study_runs_and_reports_drift():
    torch.manual_seed(0)
    solver = NeDO(width=16)
    result = study(
        solver,
        case_setup("inflation", steps=2, **COARSE),
        iterations=3,
        reference_iterations=200,
        one_step=True,
    )
    assert set(result["drift"]) == {"learned", "learned+fallback", "baseline"}
    fb = result["drift"]["learned+fallback"]
    assert fb["steps"] == 2 and len(fb["error_max_m"]) == 3
    assert 0.0 <= fb["fallback_fraction"] <= 1.0
    assert "error" in result["verify"]


def test_gas_state_starts_on_the_cushion_device():
    # advance() stacks this state with values computed from x, so it must live where x does;
    # "meta" stands in for a GPU on a machine without one
    from frontier_nedo_airbag.gas import InflatorVentGas

    tri = torch.tensor([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], device="meta")
    gas = InflatorVentGas(
        tri,
        initial_volume=1e-3,
        initial_pressure=1e5,
        inflator_mass=0.05,
        fill_time=0.03,
        fire_time=0.0,
        vent_area=1e-3,
        gas_temperature=600.0,
        dt=5e-4,
    )
    state = gas.aux_initial()
    assert {v.device.type for v in state.values()} == {"meta"}

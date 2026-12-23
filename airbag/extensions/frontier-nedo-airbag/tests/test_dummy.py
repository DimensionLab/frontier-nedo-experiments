# SPDX-License-Identifier: Apache-2.0
"""The seated occupant dummy: assets, rigid links as nodes, joints, belt, HIC, the problem."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from frontier.solvers import Step, build_problem, reference, registry
from frontier_nedo.energy import StepContext
from frontier_nedo.scene import Link, Shape

from frontier_nedo_airbag import PROBLEMS
from frontier_nedo_airbag.dummy import (
    Belts,
    DummyProblem,
    DummySetup,
    Rig,
    TearSeam,
    build_dummy,
    fit_capsule,
    hic,
    injury_summary,
    link_frame,
    load_occupant,
    shipped,
    stow,
)
from frontier_nedo_airbag.gas import InflatorVentGas
from frontier_nedo_airbag.geometry import cushion_mesh

registry.register(registry.PROBLEMS, "airbag", PROBLEMS)

F64 = torch.float64
URDF = "assets/dummy/dummy.urdf"


def _needs_newton() -> None:
    pytest.importorskip("newton")  # articulated scenes load through frontier-nedo[articulated]


def test_shipped_dummy_is_78_kg_with_13_links_and_12_joints():
    _needs_newton()
    scene, setup, data = load_occupant()
    links = [b for b in scene.links if b.mass > 0 and b.assembly == "dummy"]
    assert len(links) == 13 and sum(j.name.startswith("dummy/") for j in scene.joints) == 12
    assert sum(b.mass for b in links) + data["chest"]["mass"] == pytest.approx(78.0, abs=0.05)
    for b in links:
        assert b.visual and b.collision, b.name
        assert sum(len(v.triangles) for v in b.visual) > 3000, b.name  # detailed meshes
    names = {j.name.split("/")[-1] for j in scene.joints}
    assert names >= {"neck_upper", "neck_lower", "knee_l", "elbow_r"}
    neck = next(j for j in scene.joints if j.name.endswith("neck_lower"))
    assert neck.stiffness > 0 and neck.damping > 0  # from joints.yaml
    assert "steering" in setup and "belts" in setup


def test_scene_places_and_poses_the_dummy():
    _needs_newton()
    scene, _, _ = load_occupant()
    names = {b.name for b in scene.bodies} | {b.name.split("/")[-1] for b in scene.links}
    assert {"seat_pan", "seat_back", "floor", "knee_bolster", "steering_rim", "head"} <= names
    thigh = next(b for b in scene.links if b.name.endswith("thigh_l"))
    knee = next(j for j in scene.joints if j.name.endswith("knee_l"))
    # seated: the URDF's zero pose is the seated posture, the thigh runs forward to the knee
    assert knee.origin[0] - thigh.com[0] > 0.15
    pelvis = next(b for b in scene.links if b.name.endswith("pelvis"))
    seat = next(b for b in scene.bodies if b.name == "seat_pan")
    assert seat.shape is not None and pelvis.com[2] > seat.shape["center"][2]
    # the airbag module: a fixed can and two cover flaps on hinges that open toward the driver
    module = {b.name: b for b in scene.links if b.assembly == "module"}
    assert module["module/housing"].fixed and len(module["module/housing"].collision) == 4
    hinges = [j for j in scene.joints if j.name.startswith("module/")]
    assert {j.child for j in hinges} == {"module/flap_upper", "module/flap_lower"}
    assert all(j.lower == 0.0 and (j.upper or 0.0) > 1.5 for j in hinges)


def test_stowed_cushion_fits_the_can():
    local, _, rear, _ = cushion_mesh(0.33, 8, 0.04)
    out = stow(local, rear, 0.33, 0.063, 0.048)
    assert np.hypot(out[:, 0], out[:, 1]).max() <= 0.063 + 1e-12
    assert out[:, 2].min() >= 0.0 and out[:, 2].max() <= 0.048 + 1e-12
    # every edge is shorter than at rest: tension-only fibres store nothing
    assert (
        np.linalg.norm(out[1:] - out[:-1], axis=1).max()
        <= np.linalg.norm(local[1:] - local[:-1], axis=1).max()
    )


def test_tear_seam_holds_then_lets_go():
    link = _link(0.06, [0.0, 0.0, 0.0], np.diag([1e-4, 1.2e-4, 1.5e-4]))
    nodes, axes, half = link_frame(link)
    rig = Rig(
        ["a", "b"],
        torch.arange(12).reshape(2, 6),
        torch.stack((axes, axes)),
        torch.stack((half, half)),
        torch.zeros(2, 3, dtype=F64),
        torch.tensor([0.06, 0.06], dtype=F64),
    )
    seam = TearSeam(rig, [(0, 1, np.zeros(3))], tear_force=500.0, release=0.015)

    def opened(d: float) -> torch.Tensor:
        return torch.cat((nodes, nodes + torch.tensor([d, 0.0, 0.0], dtype=F64)))

    assert seam.force(opened(0.005)) == pytest.approx(500.0)  # the peak, at a third
    assert seam.force(opened(0.0025)) < 500.0 and seam.force(opened(0.0075)) < 500.0
    assert seam.force(opened(0.015)) == pytest.approx(0.0, abs=1e-9)
    assert seam.force(opened(0.03)) == 0.0
    ctx = StepContext(opened(0), torch.zeros(12, 3, dtype=F64), opened(0), 1e-3, 0.0, {})
    # the energy's slope along the opening is the seam force, continuous through the tear
    d = torch.linspace(0.0, 0.02, 401, dtype=F64)
    e = torch.stack([seam.energy(opened(float(v)), ctx) for v in d])
    slope = e.diff() / (d[1] - d[0])
    assert float(slope.max()) == pytest.approx(500.0, rel=1e-3)
    assert float(slope.diff().abs().max()) < 500.0 * 0.05
    torn = float(seam.energy(opened(0.03), ctx))
    assert float(seam.energy(opened(0.05), ctx)) == pytest.approx(torn)  # no force once torn


def test_capsule_fit_recovers_ends_and_radius():
    a, b, r = np.array([0.1, 0.2, 0.3]), np.array([0.4, -0.1, 0.5]), 0.05
    d = (b - a) / np.linalg.norm(b - a)
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    pts = []
    for t in np.linspace(0.0, 1.0, 9):
        for k in range(16):
            ang = 2 * math.pi * k / 16
            pts.append(a + t * (b - a) + r * (math.cos(ang) * e1 + math.sin(ang) * e2))
    pts += [a - r * d, b + r * d]
    fa, fb, fr = fit_capsule(Shape("capsule", np.asarray(pts), np.zeros((0, 3), int)))
    assert fr == pytest.approx(r, rel=1e-6)
    ends = sorted([fa, fb], key=lambda p: float(p @ d))
    assert ends[0] == pytest.approx(a, abs=1e-9) and ends[1] == pytest.approx(b, abs=1e-9)


def _link(mass: float, com, inertia) -> Link:
    return Link("dummy/head", mass, np.asarray(com, float), np.asarray(inertia, float), np.eye(4))


def test_link_frame_carries_mass_centre_and_inertia():
    inertia = np.diag([0.03, 0.025, 0.02])
    link = _link(4.5, [0.1, 0.0, 0.7], inertia)
    nodes, _, _ = link_frame(link)
    m = link.mass / 6.0
    assert nodes.mean(0).numpy() == pytest.approx(link.com, abs=1e-12)
    r = nodes.numpy() - link.com
    assert m * ((r * r).sum() * np.eye(3) - r.T @ r) == pytest.approx(inertia, rel=1e-6)


def test_rig_frames_recover_a_rigid_motion():
    link = _link(4.5, [0.1, 0.0, 0.7], np.diag([0.03, 0.025, 0.02]))
    nodes, axes, half = link_frame(link)
    rig = Rig(
        ["head"],
        torch.arange(6)[None],
        axes[None],
        half[None],
        torch.tensor(link.com[None]),
        torch.tensor([link.mass], dtype=F64),
    )
    rot = torch.tensor(
        [[math.cos(0.7), -math.sin(0.7), 0.0], [math.sin(0.7), math.cos(0.7), 0.0], [0, 0, 1]],
        dtype=F64,
    )
    shift = torch.tensor([0.3, -0.2, 1.1], dtype=F64)
    o, m = rig.frames(nodes @ rot.T + shift)
    assert o[0] == pytest.approx(shift, abs=1e-12)
    assert m[0] == pytest.approx(rot, abs=1e-12)


def test_belt_pays_out_above_its_load_limit():
    anchor_a = {"anchor": [0.0, 0.0, 0.0]}
    anchor_b = {"anchor": [1.0, 0.0, 0.0]}

    def point(x, frames, p):
        return torch.as_tensor(p["anchor"], dtype=x.dtype) if "anchor" in p else x[0]

    belts = Belts(
        {"s": {"points": [anchor_a, {"node": 0}, anchor_b], "k": 1e4, "limit": 100.0, "rest": 1.0}},
        point,
    )
    x = torch.tensor([[0.5, 0.1, 0.0]], dtype=F64)  # stretch 2 * hypot(0.5, 0.1) - 1 = 0.0198
    ctx = StepContext(x, torch.zeros_like(x), x, 1e-3, 0.0, {}, aux=belts.aux_initial())
    stretch = float(belts.stretch("s", x, ctx))
    assert float(belts.tension("s", x, ctx)) == pytest.approx(min(1e4 * stretch, 100.0))
    aux = belts.advance(ctx.aux, x, ctx, {})
    assert float(aux["belt_payout/s"]) == pytest.approx(stretch - 100.0 / 1e4)
    after = StepContext(x, torch.zeros_like(x), x, 1e-3, 0.0, {}, aux=aux)
    assert float(belts.tension("s", x, after)) == pytest.approx(100.0)


def test_hic_of_a_constant_pulse():
    t = np.linspace(0.0, 0.04, 401)
    a = np.where((t >= 0.01) & (t <= 0.03), 50.0, 0.0)
    value, t1, t2 = hic(t, a)
    assert value == pytest.approx(0.015 * 50.0**2.5, rel=2e-2)
    assert t2 - t1 == pytest.approx(0.015, abs=2e-4)


@pytest.mark.simulation
def test_dummy_problem_settles_and_its_first_steps_converge():
    _needs_newton()
    problem = build_problem("airbag/dummy", {"cells": 8, "steps": 3})
    assert "belt_payout/shoulder" in problem.aux_state()
    state = problem.initial()
    for _ in range(2):
        state, rep = reference(problem, state)
        assert rep.residual <= 1e-6 * rep.residual0 + 1e-9
    sig = problem.signals(state.x, Step(state, state.x, problem.dt, state.t))
    keys = ("head_accel_g", "chest_deflection_mm", "shoulder_belt_force_n", "neck_axial_force_n")
    for key in (*keys, "neck_flexion_moment_nm", "pressure_kpa", "cover_opening_deg"):
        assert key in sig and math.isfinite(sig[key])
    assert sig["head_rim_force_n"] == 0.0  # seated, the head is clear of the rim
    assert sig["head_rim_contact"] == 0.0
    assert sig["cover_opening_deg"] == pytest.approx(0.0, abs=0.5)  # the cover is closed
    # the visual meshes ride on the link frames: at rest they are where the scene put them
    maps = problem.visuals  # type: ignore[attr-defined]
    parts = problem.visual_parts.parts  # type: ignore[attr-defined]
    rest = problem.scene.rest.double().numpy()  # type: ignore[attr-defined]
    assert maps[0].apply(rest) == pytest.approx(parts[0].points, abs=1e-5)
    poses = problem.visual_parts.poses(state.x)  # type: ignore[attr-defined]
    r = torch.tensor(poses[:, :3, :3])
    assert (r @ r.transpose(1, 2)) == pytest.approx(torch.eye(3).expand_as(r), abs=1e-9)


@pytest.mark.simulation
def test_cover_opens_by_prescription_and_the_cushion_is_solved_from_ignition():
    _needs_newton()
    s = DummySetup(cells=8, steps=1)
    assert s.start == "cover_open"
    problem = build_dummy(s)
    # the flaps are not unknowns: they stand open as obstacles, beside a plate in the mouth
    assert not any(n.startswith("flap") for n in problem.rig.names)  # type: ignore[attr-defined]
    names = {o.name for o in problem.obstacles}
    assert {"throat", "flap_upper0", "flap_lower0"} <= names
    t_open = s.fire_time + s.cover_time
    gas = next(t for t in problem.terms if isinstance(t, InflatorVentGas))
    assert gas.fire_time == pytest.approx(s.fire_time)  # the gas enters at ignition
    x = problem.initial().x
    opening = problem.signal_fns["cover_opening_deg"]
    ctx = StepContext(x, torch.zeros_like(x), x, s.dt, 0.0, {})
    assert opening(x, ctx) == pytest.approx(0.0)
    ctx = StepContext(x, torch.zeros_like(x), x, s.dt, t_open, {})
    assert opening(x, ctx) == pytest.approx(180.0)
    parts = problem.visual_parts  # type: ignore[attr-defined]
    flaps = [k for k, p in enumerate(parts.parts) if p.motion is not None]
    assert len(flaps) == 2
    closed, opened = parts.poses(x, 0.0), parts.poses(x, t_open)
    assert closed[flaps] == pytest.approx(np.tile(np.eye(4), (2, 1, 1)))
    assert not np.allclose(opened[flaps], closed[flaps])
    # drawn before ignition the cushion is packed in the can; once the cover is open, solved
    prologue = problem.prologue  # type: ignore[attr-defined]
    xn = x.double().numpy()
    packed, solved = prologue(xn, 0.0), prologue(xn, t_open)
    rows = prologue.rows
    assert solved == pytest.approx(xn)
    width = np.ptp(packed[rows], axis=0).max()
    assert width < 0.2 < np.ptp(xn[rows], axis=0).max()


@pytest.mark.simulation  # building the problem settles the dummy in the seat
def test_occupant_can_be_another_urdf(tmp_path: Path):
    _needs_newton()
    copy = tmp_path / "mine"
    copy.mkdir()
    shutil.copytree(shipped(URDF).parent, copy, dirs_exist_ok=True)
    problem = build_dummy(DummySetup(cells=8, steps=1, occupant=str(copy / "dummy.urdf")))
    assert problem.meta["occupant"].endswith("dummy.urdf")
    assert problem.meta["occupant_mass_kg"] == pytest.approx(78.0, abs=0.05)


def test_injury_summary_reads_peaks():
    times = [0.0, 0.01, 0.02]
    signals = [
        {"head_accel_g": 0.0, "head_force_n": 0.0, "chest_deflection_mm": 1.0},
        {"head_accel_g": 40.0, "head_force_n": 100.0, "chest_deflection_mm": 30.0},
        {"head_accel_g": 10.0, "head_force_n": 10.0, "chest_deflection_mm": 20.0},
    ]
    out = injury_summary(times, signals)
    assert out["head_peak_g"] == 40.0
    assert out["chest_deflection_peak_mm"] == 30.0
    assert out["head_cushion_contact_ms"] == pytest.approx(10.0)
    assert "head_rim_contact" not in out  # no rim signal, no flag
    for s, rim in zip(signals, (0.0, 0.0, 400.0), strict=True):
        s["head_rim_force_n"] = rim
    out = injury_summary(times, signals)
    assert out["head_rim_contact"] == 1.0 and out["head_rim_peak_n"] == 400.0
    assert out["head_rim_contact_ms"] == pytest.approx(20.0)


def test_free_flight_is_the_distance_a_residual_moves_a_vertex_by_inertia_alone():
    # what free_flight() reads of a problem: step, vertex masses, free vertices
    problem = SimpleNamespace(
        dt=1e-3,
        scene=SimpleNamespace(mass=torch.tensor([1e-3, 1e-3, 2.0, 1.0])),
        free=torch.tensor([True, True, True, False]),
    )
    g = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0], [0.0, 5.0, 0.0], [9.0, 0.0, 0.0]])
    flight = DummyProblem.free_flight(problem, g)  # type: ignore[arg-type]
    assert flight.dtype == F64
    # h^2 |g| / m: the same 5 N moves a light cushion vertex 2,000 times further than a link
    assert flight.tolist() == pytest.approx([5e-3, 1e-3, 2.5e-6, 0.0], rel=1e-6)
    assert DummyProblem.free_flight(problem, g, h=2e-3)[0] == pytest.approx(2e-2)  # type: ignore[arg-type]


def test_an_export_keeps_no_traced_residual(monkeypatch):
    monkeypatch.setattr(
        "frontier_nedo.problem.Problem.gradient", lambda self, x, step: 2.0 * x, raising=True
    )
    problem = object.__new__(DummyProblem)
    x, step = torch.ones(2, 3), SimpleNamespace(h=1e-3)
    problem.__dict__["_export"] = True
    assert problem.gradient(x, step).tolist() == (2.0 * x).tolist()  # type: ignore[arg-type]
    assert problem.last_free_flight() is None
    problem.__dict__["_export"] = False
    problem.gradient(x, step)  # type: ignore[arg-type]
    assert "_seen" in problem.__dict__


@pytest.mark.simulation
def test_a_problem_remembers_the_residual_it_evaluated_last():
    _needs_newton()
    problem = build_problem("airbag/dummy", {"cells": 8, "steps": 2})
    assert problem.last_free_flight() is None  # type: ignore[attr-defined]
    step = problem.begin(problem.initial())
    x = step.start
    problem.moved(x, step)
    flight = problem.free_flight(problem.gradient(x, step))  # type: ignore[attr-defined]
    assert flight.shape == (x.shape[0],) and flight[~problem.free].abs().max() == 0.0
    assert problem.last_free_flight() == pytest.approx(flight)  # type: ignore[attr-defined]

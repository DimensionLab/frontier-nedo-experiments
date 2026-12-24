# SPDX-License-Identifier: Apache-2.0
"""Driver airbag scenarios: the ``airbag/*`` problem collection.

Vehicle frame, SI units (m, s, kg, Pa), ``x`` forward toward the steering wheel, ``z`` up.
Time zero is the start of the simulation; the inflator fired ``start_time`` before it and
the crash started ``fire_time`` before the inflator fired.

Bodies
    ``cushion``: two circular panels of coated nylon-6,6 stitched at the rim (see
    :mod:`.geometry` for the folded and inflated starting shapes); the rear panel centre over
    the retainer is fixed to the hub. ``head``: an ellipsoid of soft tissue over a stiff
    core, joined to a pivot on the torso by a neck. ``torso``: an ellipsoid whose core follows
    the belted chest motion; the soft tissue around it is free.

Loads
    Crash pulse: a half sine of peak ``peak_g`` and velocity change ``delta_v``; in the
    vehicle frame it is a forward pseudo-force on every mass. The belted chest follows the
    free-flight relative motion saturated at ``chest_excursion`` (a load-limited belt). The
    head follows from inertia, the neck and contact. The cushion fills from a pyrotechnic
    inflator (fill curve: smoothstep of the gas mass over ``fill_time``) and vents through two
    orifices.

Parameter sources (ranges are what training samples)
    Fabric: areal density 0.17-0.25 kg/m^2 (coated 470 dtex nylon-6,6). Membrane stiffness
    ``E t`` 2e4-8e4 N/m: the low-strain stiffness of woven fabric is set by yarn crimp and is
    a fraction of the yarn-level value (about 1e5 N/m). Bending near zero (1e-5 N m).
    Inflator: 35-65 g of gas over 20-40 ms at an effective temperature of 450-750 K,
    ``R = 297 J/(kg K)``; a 60 l driver cushion then peaks at 20-60 kPa gauge without load.
    Vents: two orifices of 20-45 mm, discharge coefficient 0.65. Head: 4.5 kg (50th
    percentile adult male), soft-tissue shear modulus 2-20 kPa (Poisson ratio 0.476), core
    5 MPa. Pulse: 50-60 km/h frontal tests show 30-40 g peaks. Chest excursion 80-200 mm.

Limits: uniform pressure, no jet or gas dynamics; one fold direction instead of a production
fold pattern; simplified anatomy without seat or legs; a neck without flexion stiffness;
torso motion prescribed. Not a certified occupant model; nothing here is correlated to tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact
from frontier_nedo.energy import (
    FrameAcceleration,
    HingeBending,
    MembraneNeoHookean,
    SolidHyperelastic,
    Springs,
    StepContext,
    stable_lame,
)
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.problem import Problem
from frontier_nedo.scenarios import Collection, device_of, pick
from frontier_nedo.shapes import ellipsoid_tets

from .gas import P_AMBIENT, InflatorVentGas, enclosed_volume
from .geometry import (
    accordion_fold,
    cushion_mesh,
    folded_thickness,
    frame,
    inflate,
    inflated_depth,
)
from .report import AirbagReport, contact_force_on

PROBLEMS = Collection()
register = PROBLEMS.register

G = 9.81
CUSHION, HEAD, TORSO = 0, 1, 2
HEAD_MASS = 4.5  # kg
HEAD_RADII = (0.10, 0.078, 0.115)  # m
HEAD_CENTRE = (0.02, 0.0, 0.80)
TORSO_RADII = (0.11, 0.17, 0.22)
TORSO_CENTRE = (0.0, 0.0, 0.42)
CORE_SHEAR = 5e6  # Pa, head core (skull and brain lumped as one stiff solid)
TISSUE_POISSON = 0.476
# a rollout ends where the occupant's soft tissue is stretched further than this: under the
# nominal 35 g pulse the 8 kPa tissue flows around its cores (1.9 times its length at 16 ms,
# 3.3 at 40 ms, also in the converged solution). Human belly fat is reported to fail at a
# stretch of 1.21 (Sommer et al., as quoted in later reviews). The
# limit sits above it on purpose: it marks a state that cannot be right, not an injury.
TISSUE_STRETCH_LIMIT = 1.5
FABRIC_POISSON = 0.25
CONTACT_RADIUS = 0.006  # m
CONTACT_QUERY = 0.024
CONTACT_STIFFNESS = 5e6  # J/m^3 in k (r - d)^3
RETAINER_RADIUS = 0.06


@dataclass
class Setup:
    """Every parameter of one airbag simulation (SI units, angles in degrees)."""

    cushion_radius: float = 0.33
    fabric_et: float = 5e4  # N/m
    fabric_density: float = 0.2  # kg/m^2
    inflator_mass: float = 0.05  # kg
    fill_time: float = 0.03  # s
    gas_temperature: float = 600.0  # K
    vent_diameter: float = 0.035  # m, each of two vents
    hub_distance: float = 0.30  # m, sternum to hub along the deployment axis
    column_angle: float = 22.0  # deg
    delta_v: float = 15.6  # m/s, 0 for a static (bench) deployment
    peak_g: float = 35.0
    fire_time: float = 0.015  # s from crash start to inflator ignition
    chest_excursion: float = 0.14  # m
    tissue_mu: float = 8e3  # Pa
    friction: float = 0.4
    cells: int = 16  # mesh lines across the cushion diameter (even)
    occupant_resolution: int = 9
    gap: float = 0.04  # m, rest depth of the flat-packed double cone
    start: str = "folded"  # folded | flat | inflated
    fold_compression: float = 0.6
    pleat_columns: int = 1  # mesh strips per pleat face
    inflated_angle: float = 1.0  # rad, half-angle of the inflated caps
    initial_gauge_kpa: float = 0.0  # inflated starts only
    start_time: float = 0.0  # s after ignition (inflated starts: the inflator has burnt out)
    clearance: float = 0.02  # m, inflated starts: cushion front to sternum at time zero
    occupant: bool = True
    dt: float = 5e-4
    steps: int = 140


def pulse(
    delta_v: float, peak_g: float
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    """Half-sine pulse: ``(accel(tau), free relative displacement(tau))`` from crash onset."""
    if delta_v <= 0.0 or peak_g <= 0.0:
        return (lambda tau: 0.0), (lambda tau: 0.0)
    a_max = peak_g * G
    dur = math.pi * delta_v / (2.0 * a_max)

    def accel(tau: float) -> float:
        return a_max * math.sin(math.pi * tau / dur) if 0.0 <= tau <= dur else 0.0

    def disp(tau: float) -> float:
        if tau <= 0.0:
            return 0.0
        k = a_max * dur / math.pi
        if tau <= dur:
            return k * (tau - dur / math.pi * math.sin(math.pi * tau / dur))
        return k * dur + delta_v * (tau - dur)

    return accel, disp


def _inside(points: torch.Tensor, centre: torch.Tensor, radii: tuple, margin: float) -> bool:
    r = torch.tensor(radii, dtype=points.dtype) + margin
    return bool((((points - centre) / r).norm(dim=-1) < 1.0).any())


def build(s: Setup, device: torch.device | str = "cpu") -> Problem:
    """The airbag problem of one :class:`Setup`."""
    dev = torch.device(device)
    f64 = torch.float64
    radius = s.cushion_radius
    local, tris, rear, column = cushion_mesh(radius, s.cells, s.gap)
    if s.start == "folded":
        start_local = accordion_fold(
            local,
            column,
            s.cells,
            compression=s.fold_compression,
            pleat_columns=s.pleat_columns,
            strip_columns=max(1, math.ceil(RETAINER_RADIUS / (2 * radius / s.cells))),
        )
        face = s.pleat_columns * 2 * radius / s.cells
        depth = folded_thickness(s.gap, s.fold_compression, face)
    elif s.start == "inflated":
        start_local = inflate(local, rear, radius, s.inflated_angle)
        depth = inflated_depth(radius, s.inflated_angle)
    elif s.start == "flat":
        start_local, depth = local.copy(), s.gap
    else:
        raise ValueError(f"unknown start shape {s.start!r} (folded, flat or inflated)")
    axes = frame(s.column_angle)

    accel, disp = pulse(s.delta_v, s.peak_g)
    t0 = s.start_time

    def chest(t: float) -> float:
        if s.chest_excursion <= 0.0:
            return 0.0
        return s.chest_excursion * math.tanh(disp(t + t0 + s.fire_time) / s.chest_excursion)

    def chest_rate(t: float) -> float:
        e = 1e-5
        return (chest(t + e) - chest(t - e)) / (2.0 * e)

    torso_c = torch.tensor(TORSO_CENTRE, dtype=f64)
    head_c = torch.tensor(HEAD_CENTRE, dtype=f64)
    sternum = torso_c + torch.tensor([TORSO_RADII[0], 0.0, 0.0], dtype=f64)
    fwd64 = torch.tensor([1.0, 0.0, 0.0], dtype=f64)
    hub_distance = s.hub_distance
    if s.start == "inflated" and s.occupant:
        hub_distance = depth + s.clearance + chest(0.0)
    # move the module away until the starting cushion clears the occupant at time zero
    margin = 2.0 * CONTACT_RADIUS + 0.004
    shift = chest(0.0) * fwd64
    for _ in range(80):
        hub = sternum - axes[2] * hub_distance
        start_pts = hub + torch.as_tensor(start_local) @ axes
        if not s.occupant or not (
            _inside(start_pts, torso_c + shift, TORSO_RADII, margin)
            or _inside(start_pts, head_c + shift, HEAD_RADII, margin)
        ):
            break
        hub_distance += 0.005
    hub = sternum - axes[2] * hub_distance
    rest_pts = hub + torch.as_tensor(local) @ axes
    start_pts = hub + torch.as_tensor(start_local) @ axes
    rho = np.hypot(local[:, 0], local[:, 1])
    retainer = torch.as_tensor(rear & (rho < RETAINER_RADIUS + 1e-9))
    bodies = [
        Body(
            "cushion",
            rest_pts,
            triangles=torch.as_tensor(tris),
            pinned=retainer,
            density=s.fabric_density,
            thickness=3e-4,
        )
    ]
    head_core_t = torch.zeros(0, dtype=torch.bool)
    head_core_v = torch.zeros(0, dtype=torch.long)
    if s.occupant:
        n = s.occupant_resolution
        hp, ht = ellipsoid_tets(HEAD_RADII, n, center=HEAD_CENTRE, dtype=f64)
        hvol = float(torch.linalg.det((hp[ht][:, 1:] - hp[ht][:, :1]).transpose(1, 2)).sum() / 6)
        head_r = torch.tensor(HEAD_RADII, dtype=f64)
        head_core_v = torch.nonzero(((hp - head_c) / head_r).norm(dim=-1) < 0.75).flatten()
        head_core_t = ((hp[ht].mean(1) - head_c) / head_r).norm(dim=-1) < 0.75
        bodies.append(Body("head", hp, tets=ht, density=HEAD_MASS / hvol))
        tp, tt = ellipsoid_tets(TORSO_RADII, n, center=TORSO_CENTRE, dtype=f64)
        torso_core = ((tp - torso_c) / torch.tensor(TORSO_RADII, dtype=f64)).norm(dim=-1) < 0.7
        bodies.append(Body("torso", tp, tets=tt, pinned=torso_core, density=1050.0))
    scene = Scene(bodies).to(dev, torch.float32)
    fwd = torch.tensor([1.0, 0.0, 0.0], device=dev)
    body_id = scene.body_id
    cushion_n = bodies[0].vertex_count

    x0 = scene.rest.clone()
    x0[:cushion_n] = start_pts.to(dev, torch.float32)
    v0 = torch.zeros_like(x0)
    occupant = body_id != CUSHION
    x0[occupant] += chest(0.0) * fwd
    v0[occupant & ~scene.pinned] = chest_rate(0.0) * fwd

    pinned_start = x0[scene.pinned].clone()
    pinned_torso = body_id[scene.pinned] == TORSO

    def pinned_targets(t: float) -> torch.Tensor:
        out = pinned_start.clone()
        out[pinned_torso] += (chest(t) - chest(0.0)) * fwd
        return out

    pivot0 = torch.tensor([0.0, 0.0, 0.66], dtype=torch.float32, device=dev)

    def controls(t: float) -> dict[str, Any]:
        return {
            "crash_accel": accel(t + t0 + s.fire_time),
            "neck_pivot": pivot0 + chest(t) * fwd,
        }

    # -- terms ---------------------------------------------------------------------------------
    cushion_tri = scene.triangles[body_id[scene.triangles[:, 0]] == CUSHION]
    mu_m, lam_m = stable_lame(s.fabric_et, FABRIC_POISSON, membrane=True)
    terms: list[Any] = [
        MembraneNeoHookean(scene, cushion_tri, mu_m, lam_m),
        HingeBending(scene, cushion_tri, 1e-5),
    ]
    tissue_tets = scene.tets
    if s.occupant:
        scale = torch.ones(tissue_tets.shape[0], dtype=torch.float32, device=dev)
        head_tet = body_id[tissue_tets[:, 0]] == HEAD
        scale[torch.nonzero(head_tet).flatten()[head_core_t.to(dev)]] = CORE_SHEAR / s.tissue_mu
        young = 2.0 * s.tissue_mu * (1.0 + TISSUE_POISSON)
        mu_t, lam_t = stable_lame(young, TISSUE_POISSON)
        terms.append(
            SolidHyperelastic(
                scene,
                tissue_tets,
                mu=mu_t,
                lam=lam_t,
                scale=scale,
                stretch_limit=TISSUE_STRETCH_LIMIT,
            )
        )

    vent_area = 2 * math.pi * (0.5 * s.vent_diameter) ** 2
    inflated = s.start == "inflated"
    gas = InflatorVentGas(
        cushion_tri,
        initial_volume=float(enclosed_volume(x0.double(), cushion_tri)),
        initial_pressure=P_AMBIENT + 1e3 * s.initial_gauge_kpa if inflated else P_AMBIENT,
        inflator_mass=0.0 if inflated else s.inflator_mass,
        fill_time=s.fill_time,
        fire_time=-t0,
        vent_area=vent_area,
        gas_temperature=s.gas_temperature,
        dt=s.dt,
    )
    terms += [gas, FrameAcceleration(scene, (1.0, 0.0, 0.0), control="crash_accel")]

    hub_box = Obstacle(
        "hub",
        "box",
        {
            "center": (hub - axes[2] * 0.038).to(dev, torch.float32),
            "half": torch.tensor([0.075, 0.075, 0.03], device=dev),
            "rotation": axes.T.contiguous().to(dev, torch.float32),
        },
    )
    rim_r, rim_tube, segments = 0.19, 0.014, 10
    rim_c = hub - axes[2] * 0.03
    obstacles = [hub_box]
    for k in range(segments):
        a0, a1 = 2 * math.pi * k / segments, 2 * math.pi * (k + 1) / segments
        pa = rim_c + rim_r * (math.cos(a0) * axes[0] + math.sin(a0) * axes[1])
        pb = rim_c + rim_r * (math.cos(a1) * axes[0] + math.sin(a1) * axes[1])
        obstacles.append(
            Obstacle(
                f"rim{k}",
                "capsule",
                {
                    "a": pa.to(dev, torch.float32),
                    "b": pb.to(dev, torch.float32),
                    "radius": rim_tube,
                },
            )
        )
    surface = scene.triangles.unique()
    obstacle_contact = ObstacleContact(
        obstacles,
        surface[~scene.pinned[surface]],
        radius=CONTACT_RADIUS,
        stiffness=CONTACT_STIFFNESS,
        friction=s.friction,
    )
    pair = PairContact(
        scene,
        radius=CONTACT_RADIUS,
        query_radius=CONTACT_QUERY,
        stiffness=CONTACT_STIFFNESS,
        friction=s.friction,
        rest_exclusion=0.014,
    )
    terms += [obstacle_contact, pair]
    head_off = scene.offsets[HEAD] if s.occupant else 0
    head_core_all = head_core_v.to(dev) + head_off
    neck = None
    if s.occupant:
        rest_core = scene.rest[head_core_all]
        neck = Springs(
            anchors=pivot0,
            anchor_vertices=head_core_all,
            stiffness=2e5 / max(int(head_core_all.numel()), 1),  # 2e5 N/m in total
            rest_length=(rest_core - pivot0).norm(dim=-1),
            control="neck_pivot",
        )
        terms.append(neck)
    terms.append(
        AirbagReport(
            scene,
            tissue_tets=tissue_tets,
            membrane_triangles=cushion_tri,
            membrane_stiffness=s.fabric_et,
            contacts=[pair],
            obstacle_contacts=[obstacle_contact],
        )
    )

    # -- signals -------------------------------------------------------------------------------
    front_centre = int(np.flatnonzero(~rear)[0])
    hub_dev = hub.to(dev, torch.float32)
    axis = axes[2].to(dev, torch.float32)
    # tensor operations only, so a deployed step computes them too
    signals: dict[str, Callable[[torch.Tensor, StepContext], float | torch.Tensor]] = {
        "pressure_kpa": lambda x, ctx: (gas.pressure(x, ctx, at_start=True) - gas.p_amb) / 1e3,
        "volume_l": lambda x, ctx: 1e3 * gas.volume(x.detach()),
        "gas_mass_g": lambda x, ctx: 1e3 * gas.step_q(ctx)[0] / gas.rt,
        "deploy_depth_mm": lambda x, ctx: (
            1e3 * ((x[front_centre].detach() - hub_dev.to(x.dtype)) * axis.to(x.dtype)).sum()
        ),
        "crash_accel_g": lambda x, ctx: (
            torch.as_tensor(ctx.controls.get("crash_accel", 0.0), dtype=x.dtype) / G
        ),
    }
    if s.occupant and neck is not None:
        head_v = torch.arange(head_off, head_off + bodies[HEAD].vertex_count, device=dev)
        head_surface = surface[body_id[surface] == HEAD]
        head_core_rest = scene.rest[head_core_all].mean(0)
        neck_term = neck

        def force_on_head(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            f = contact_force_on(pair, x, body_id, HEAD)
            with torch.enable_grad():
                xr = x.detach().requires_grad_(True)
                d = obstacle_contact.distances(xr, ctx)
                e = obstacle_contact.k * (obstacle_contact.r - d).clamp_min(0).pow(3).sum()
                e = e + neck_term.energy(xr, ctx)
                (g,) = torch.autograd.grad(e, xr)
            return f - g[head_v].sum(0)

        signals |= {
            "head_force_n": lambda x, ctx: contact_force_on(pair, x, body_id, HEAD, CUSHION).norm(),
            "torso_force_n": lambda x, ctx: contact_force_on(
                pair, x, body_id, TORSO, CUSHION
            ).norm(),
            "head_accel_g": lambda x, ctx: force_on_head(x, ctx).norm() / HEAD_MASS / G,
            "head_excursion_mm": lambda x, ctx: (
                1e3 * (x[head_core_all].mean(0)[0] - head_core_rest[0].to(x.dtype))
            ),
            "head_hub_clearance_mm": lambda x, ctx: (
                1e3 * hub_box.sdf(x[head_surface].detach(), ctx).min()
            ),
        }
    setup = asdict(s) | {"hub_distance": hub_distance}
    return Problem(
        "airbag",
        scene,
        terms,
        dt=s.dt,
        steps=s.steps,
        pinned_targets=pinned_targets,
        controls=controls,
        initial_positions=x0,
        initial_velocity=v0,
        obstacles=obstacles,
        signal_fns=signals,
        meta={
            "domain": "airbag",
            "units": "SI",
            "setup": setup,
            "head_mass_kg": HEAD_MASS,
            "vent_area_m2": vent_area,
            "contact_radius_m": CONTACT_RADIUS,
        },
    )


# -- parameter ranges -----------------------------------------------------------------------------


def _common(params: dict[str, Any], gen: torch.Generator) -> dict[str, Any]:
    """Cushion, fabric, gas and tissue: the same ranges in every scenario."""
    return {
        "cushion_radius": pick(params, "cushion_radius", gen, 0.30, 0.36),
        "fabric_et": pick(params, "fabric_et", gen, 2e4, 8e4, log=True),
        "fabric_density": pick(params, "fabric_density", gen, 0.17, 0.25),
        "inflator_mass": pick(params, "inflator_mass", gen, 0.035, 0.065),
        "fill_time": pick(params, "fill_time", gen, 0.02, 0.04),
        "gas_temperature": pick(params, "gas_temperature", gen, 450.0, 750.0),
        "vent_diameter": pick(params, "vent_diameter", gen, 0.02, 0.045),
        "column_angle": pick(params, "column_angle", gen, 15.0, 30.0),
        "tissue_mu": pick(params, "tissue_mu", gen, 2e3, 2e4, log=True),
        "friction": pick(params, "friction", gen, 0.2, 0.6),
        "fold_compression": pick(params, "fold_compression", gen, 0.5, 0.75),
        "pleat_columns": round(pick(params, "pleat_columns", gen, 0.5, 2.5)),
    }


def _crash(params: dict[str, Any], gen: torch.Generator) -> dict[str, Any]:
    return {
        "delta_v": pick(params, "delta_v", gen, 11.0, 17.0),
        "peak_g": pick(params, "peak_g", gen, 25.0, 45.0),
        "fire_time": pick(params, "fire_time", gen, 0.010, 0.025),
        "chest_excursion": pick(params, "chest_excursion", gen, 0.08, 0.20),
    }


def _mesh(params: dict[str, Any]) -> dict[str, Any]:
    keys = ("cells", "occupant_resolution", "dt", "gap")
    return {k: type(getattr(Setup, k))(params[k]) for k in keys if k in params}


def _built(values: dict[str, Any], params: dict[str, Any]) -> Problem:
    """Build, split into ``substeps`` steps per time step: ``dt`` divided and ``steps``
    multiplied by it (the same end time). The problem keeps ``substeps`` and ``macro_dt``."""
    n = int(params.get("substeps", 1))
    if n < 1:
        raise ValueError(f"substeps must be 1 or more, got {n}")
    macro_dt = float(values.get("dt", Setup.dt))
    values = values | {"dt": macro_dt / n, "steps": int(values["steps"]) * n}
    problem = build(Setup(**values), device_of(params))
    problem.substeps = n  # type: ignore[attr-defined]
    problem.macro_dt = macro_dt  # type: ignore[attr-defined]
    return problem


@register(
    "inflation",
    "A folded driver cushion inflates on the bench: inflator fill curve, vents, no occupant",
)
def inflation(params: dict[str, Any], gen: torch.Generator) -> Problem:
    values = _common(params, gen) | _mesh(params)
    values |= {"delta_v": 0.0, "occupant": False, "start": params.get("start", "folded")}
    values["steps"] = int(params.get("steps", 100))
    return _built(values, params)


@register(
    "deploy",
    "A folded driver airbag inflates and loads a soft-tissue head and torso in a frontal crash",
)
def deploy(params: dict[str, Any], gen: torch.Generator) -> Problem:
    values = _common(params, gen) | _crash(params, gen) | _mesh(params)
    values["hub_distance"] = pick(params, "hub_distance", gen, 0.22, 0.40)
    values["start"] = params.get("start", "folded")
    values["steps"] = int(params.get("steps", 140))
    return _built(values, params)


@register(
    "occupant",
    "The occupant's head and thorax load an inflated, venting cushion: contact from the start",
)
def occupant(params: dict[str, Any], gen: torch.Generator) -> Problem:
    values = _common(params, gen) | _crash(params, gen) | _mesh(params)
    values |= {
        "start": "inflated",
        "inflated_angle": pick(params, "inflated_angle", gen, 0.85, 1.1),
        "initial_gauge_kpa": pick(params, "initial_gauge_kpa", gen, 10.0, 45.0),
        "start_time": pick(params, "start_time", gen, 0.025, 0.040),
        "clearance": pick(params, "clearance", gen, 0.0, 0.03),
    }
    values["steps"] = int(params.get("steps", 80))
    return _built(values, params)


@register(
    "out_of_position",
    "The occupant is close to the module when the folded airbag fires (out of position)",
)
def out_of_position(params: dict[str, Any], gen: torch.Generator) -> Problem:
    values = _common(params, gen) | _crash(params, gen) | _mesh(params)
    values["hub_distance"] = pick(params, "hub_distance", gen, 0.10, 0.18)
    values["chest_excursion"] = pick(params, "chest_excursion", gen, 0.15, 0.22)
    values["start"] = params.get("start", "folded")
    values["steps"] = int(params.get("steps", 100))
    return _built(values, params)
